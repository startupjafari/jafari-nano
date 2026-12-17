import type { ReactNode } from 'react';
import { Ban, TriangleAlert } from 'lucide-react';

import type {
  FusionCompatibilityReport,
  FusionIssue,
  FusionSuggestion,
  MethodKind,
} from '../../api/platform';
import { useDescribeReason } from '../../api/reasons/describe';
import { num, sig } from '../../lib/format';
import { INTL_LOCALE, useLocale, useT, type Translate } from '../../shared/lib/i18n';
import { Alert, AlertDescription, AlertTitle } from '../../shared/ui/alert';
import { Badge } from '../../shared/ui/badge';
import { KeyValueList } from '../../shared/ui/key-value-list';
import { SectionPanel } from '../../shared/ui/section-panel';
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '../../shared/ui/table';
import { fusionMessages } from './messages';

type T = Translate<typeof fusionMessages.ru>;

export function methodLabel(t: T, m: MethodKind): string {
  return t(`method.${m}`);
}

/** Cosine / distance with 4 decimals in the current locale ("—" when unknown). */
function useFixed() {
  const locale = useLocale();
  const nf = new Intl.NumberFormat(INTL_LOCALE[locale], {
    minimumFractionDigits: 4,
    maximumFractionDigits: 4,
  });
  return (v: number | null) => (v === null || !Number.isFinite(v) ? '—' : nf.format(v));
}

function YesNo({ ok }: { ok: boolean }) {
  const t = useT(fusionMessages);
  return <Badge variant={ok ? 'success' : 'destructive'}>{ok ? t('yes') : t('no')}</Badge>;
}

function Mono({ children, title }: { children: ReactNode; title?: string }) {
  return (
    <span className="truncate font-mono text-xs" data-selectable title={title}>
      {children}
    </span>
  );
}

/**
 * The compatibility report of `POST /fusion/analyze`. `ids` are the registry ids in the order
 * they were analysed: every index in the report (dims, pairs, lineage) points into it.
 */
export function AnalysisReport({
  report,
  ids,
}: {
  report: FusionCompatibilityReport;
  ids: readonly string[];
}) {
  const t = useT(fusionMessages);
  const name = (i: number) => ids[i] ?? report.models[i]?.name ?? `#${i}`;
  return (
    <div className="flex flex-col gap-4" data-fusion-report="">
      <div className="grid gap-4 lg:grid-cols-2">
        <SectionPanel title={t('rep.summaryTitle')} subtitle={t('rep.summarySubtitle')}>
          <KeyValueList
            items={[
              [t('rep.archEqual'), <YesNo key="a" ok={report.architecture_equal} />],
              [t('rep.tensorsIdentical'), <YesNo key="b" ok={report.tensors.identical} />],
              [t('rep.layerPatterns'), <YesNo key="c" ok={report.tensors.layer_patterns_match} />],
              [
                t('rep.base'),
                report.base === null ? t('none') : <Mono key="d">{name(report.base)}</Mono>,
              ],
              [
                t('rep.compatible'),
                report.compatible_methods.length === 0 ? (
                  t('none')
                ) : (
                  <span key="e" className="flex flex-wrap gap-1" data-compatible-methods="">
                    {report.compatible_methods.map((m) => (
                      <Badge key={m} variant="success">
                        {methodLabel(t, m)}
                      </Badge>
                    ))}
                  </span>
                ),
              ],
            ]}
          />
        </SectionPanel>
        <SectionPanel title={t('rep.issuesTitle')} subtitle={t('rep.issuesSubtitle')}>
          {report.blockers.length + report.warnings.length === 0 ? (
            <p className="text-sm text-muted-foreground">{t('rep.noIssues')}</p>
          ) : (
            <div className="flex flex-col gap-3">
              {report.blockers.map((b, i) => (
                <Issue key={`b-${i}`} issue={b} blocker />
              ))}
              {report.warnings.map((w, i) => (
                <Issue key={`w-${i}`} issue={w} />
              ))}
            </div>
          )}
        </SectionPanel>
      </div>

      <ModelsTable report={report} name={name} />

      <div className="grid gap-4 lg:grid-cols-2">
        <DimsTable report={report} name={name} />
        <SectionPanel title={t('rep.tensorTitle')} subtitle={t('rep.tensorSubtitle')}>
          <div className="flex flex-col gap-3">
            <KeyValueList
              items={[
                [t('rep.common'), num(report.tensors.common)],
                [
                  t('rep.missing'),
                  report.tensors.missing_vs_first
                    .map((n, i) => (i === 0 ? null : `${name(i)}: ${num(n)}`))
                    .filter(Boolean)
                    .join(' · ') || '—',
                ],
                [
                  t('rep.extra'),
                  report.tensors.extra_vs_first
                    .map((n, i) => (i === 0 ? null : `${name(i)}: ${num(n)}`))
                    .filter(Boolean)
                    .join(' · ') || '—',
                ],
                [t('rep.shapeMismatches'), num(report.tensors.shape_mismatch_count)],
              ]}
            />
            {report.tensors.differing_names.length > 0 && (
              <div className="flex flex-col gap-1">
                <p className="text-xs font-medium">{t('rep.differing')}</p>
                <ul className="flex flex-col gap-1">
                  {report.tensors.differing_names.map((n) => (
                    <li key={n} className="min-w-0">
                      <Mono title={n}>{n}</Mono>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        </SectionPanel>
        <SectionPanel
          title={t('rep.tokTitle')}
          subtitle={t('rep.tokSubtitle')}
          bodyClassName={report.tokenizers.length ? 'p-0' : undefined}
        >
          {report.tokenizers.length === 0 ? (
            <p className="text-sm text-muted-foreground">{t('rep.tokNone')}</p>
          ) : (
            <Table fixed cols={['55%', '45%']}>
              <TableHeader>
                <TableRow>
                  <TableHead>{t('col.pair')}</TableHead>
                  <TableHead>{t('col.compat')}</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {report.tokenizers.map((p) => (
                  <TableRow key={`${p.a}-${p.b}`}>
                    <TableCell>
                      <Mono>
                        {name(p.a)} ↔ {name(p.b)}
                      </Mono>
                    </TableCell>
                    <TableCell>
                      <Badge
                        variant={
                          p.compat === 'identical'
                            ? 'success'
                            : p.compat === 'incompatible'
                              ? 'destructive'
                              : 'warning'
                        }
                      >
                        {t(`tok.${p.compat}`)}
                      </Badge>
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          )}
        </SectionPanel>
        <Suggestions items={report.suggestions} name={name} />
      </div>

      <Lineage report={report} name={name} />
    </div>
  );
}

function Issue({ issue, blocker = false }: { issue: FusionIssue; blocker?: boolean }) {
  const t = useT(fusionMessages);
  const describe = useDescribeReason();
  return (
    <Alert variant={blocker ? 'destructive' : 'warning'} data-issue={issue.code}>
      {blocker ? <Ban aria-hidden /> : <TriangleAlert aria-hidden />}
      <AlertTitle className="font-mono text-xs">{issue.code}</AlertTitle>
      <AlertDescription>
        <span>{describe(issue)}</span>
        {issue.blocks && issue.blocks.length > 0 && (
          <span className="text-xs">
            {t('rep.blocks', { list: issue.blocks.map((m) => methodLabel(t, m)).join(', ') })}
          </span>
        )}
      </AlertDescription>
    </Alert>
  );
}

function ModelsTable({
  report,
  name,
}: {
  report: FusionCompatibilityReport;
  name: (i: number) => string;
}) {
  const t = useT(fusionMessages);
  return (
    <SectionPanel
      title={t('rep.modelsTitle')}
      subtitle={t('rep.modelsSubtitle')}
      bodyClassName="p-0"
    >
      <Table fixed cols={['22%', '16%', '10%', '12%', '14%', '10%', '16%']}>
        <TableHeader>
          <TableRow>
            <TableHead>{t('col.model')}</TableHead>
            <TableHead>{t('col.arch')}</TableHead>
            <TableHead numeric>{t('col.tensors')}</TableHead>
            <TableHead numeric>{t('col.params')}</TableHead>
            <TableHead>{t('col.dtypes')}</TableHead>
            <TableHead numeric>{t('col.vocab')}</TableHead>
            <TableHead>{t('col.license')}</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {report.models.map((m, i) => (
            <TableRow key={`${m.dir}-${i}`}>
              <TableCell>
                <div className="flex min-w-0 flex-col gap-1">
                  <Mono title={m.dir}>{name(i)}</Mono>
                  {report.base === i && (
                    <Badge variant="info" className="w-fit">
                      {t('rep.base')}
                    </Badge>
                  )}
                </div>
              </TableCell>
              <TableCell className="truncate" title={m.model_type ?? undefined}>
                {m.architecture ?? '—'}
              </TableCell>
              <TableCell className="text-right tabular-nums">{num(m.tensors)}</TableCell>
              <TableCell className="text-right tabular-nums">{sig(m.float_params)}</TableCell>
              <TableCell className="truncate font-mono text-xs">{m.dtypes.join(', ')}</TableCell>
              <TableCell className="text-right tabular-nums">{num(m.tokenizer_vocab)}</TableCell>
              <TableCell className="truncate" title={m.license ?? undefined}>
                {m.license ?? '—'}
              </TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </SectionPanel>
  );
}

function DimsTable({
  report,
  name,
}: {
  report: FusionCompatibilityReport;
  name: (i: number) => string;
}) {
  const t = useT(fusionMessages);
  const n = report.models.length;
  const each = `${Math.floor(56 / Math.max(n, 1))}%`;
  return (
    <SectionPanel
      title={t('rep.dimsTitle')}
      subtitle={t('rep.dimsSubtitle')}
      bodyClassName={report.dims.length ? 'p-0' : undefined}
    >
      {report.dims.length === 0 ? (
        <p className="text-sm text-muted-foreground">{t('rep.dimsEmpty')}</p>
      ) : (
        <Table fixed cols={['28%', ...Array.from({ length: n }, () => each), '16%']}>
          <TableHeader>
            <TableRow>
              <TableHead>{t('col.key')}</TableHead>
              {report.models.map((_, i) => (
                <TableHead key={i} numeric title={name(i)}>
                  {name(i)}
                </TableHead>
              ))}
              <TableHead>{t('col.equal')}</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {report.dims.map((d) => (
              <TableRow key={d.key} data-dim={d.key}>
                <TableCell className="truncate font-mono text-xs">{d.key}</TableCell>
                {d.values.map((v, i) => (
                  <TableCell key={i} className="text-right tabular-nums">
                    {v === null ? '—' : num(v)}
                  </TableCell>
                ))}
                <TableCell>
                  <Badge variant={d.equal ? 'success' : 'destructive'}>
                    {d.equal ? t('rep.equalYes') : t('rep.equalNo')}
                  </Badge>
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}
    </SectionPanel>
  );
}

function Lineage({
  report,
  name,
}: {
  report: FusionCompatibilityReport;
  name: (i: number) => string;
}) {
  const t = useT(fusionMessages);
  const fixed = useFixed();
  const { declared, pairs, measured } = report.lineage;
  return (
    <SectionPanel
      title={t('rep.lineageTitle')}
      subtitle={t('rep.lineageSubtitle')}
      actions={measured ? <Badge variant="info">{t('rep.sample')}</Badge> : undefined}
    >
      <div className="flex flex-col gap-4">
        <div className="flex flex-col gap-1">
          <p className="text-sm font-semibold">{t('rep.declared')}</p>
          {declared.length === 0 ? (
            <p className="text-sm text-muted-foreground">{t('rep.declaredNone')}</p>
          ) : (
            <ul className="flex flex-col gap-1 text-sm">
              {declared.map((d, i) => (
                <li key={`${d.model}-${i}`} className="flex flex-wrap items-center gap-2">
                  <Mono>
                    {t('rep.declaredItem', { model: name(d.model), declared: d.declared })}
                  </Mono>
                  {d.matches_input !== null && (
                    <Badge variant="info">
                      {t('rep.declaredMatches', { model: name(d.matches_input) })}
                    </Badge>
                  )}
                </li>
              ))}
            </ul>
          )}
        </div>
        {!measured ? (
          <p className="text-sm text-muted-foreground">{t('rep.notMeasured')}</p>
        ) : (
          <>
            <p className="text-xs text-muted-foreground">{t('rep.sampleNote')}</p>
            <Table fixed cols={['28%', '14%', '14%', '16%', '14%', '14%']}>
              <TableHeader>
                <TableRow>
                  <TableHead>{t('col.pair')}</TableHead>
                  <TableHead numeric>{t('col.weightedCos')}</TableHead>
                  <TableHead numeric>{t('col.medianCos')}</TableHead>
                  <TableHead numeric>{t('col.minCos')}</TableHead>
                  <TableHead numeric>{t('col.relDist')}</TableHead>
                  <TableHead>{t('col.relation')}</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {pairs.map((p) => (
                  <TableRow key={`${p.a}-${p.b}`} data-pair={`${p.a}-${p.b}`}>
                    <TableCell>
                      <Mono>
                        {name(p.a)} ↔ {name(p.b)}
                      </Mono>
                    </TableCell>
                    <TableCell className="text-right tabular-nums">
                      {fixed(p.weighted_cosine)}
                    </TableCell>
                    <TableCell className="text-right tabular-nums">
                      {fixed(p.median_cosine)}
                    </TableCell>
                    <TableCell
                      className="text-right tabular-nums"
                      title={p.min_cosine_tensor ?? undefined}
                    >
                      {fixed(p.min_cosine)}
                    </TableCell>
                    <TableCell className="text-right tabular-nums">
                      {fixed(p.weighted_rel_distance)}
                    </TableCell>
                    <TableCell>
                      <Badge
                        variant={
                          p.relation === 'same_base'
                            ? 'success'
                            : p.relation === 'unrelated'
                              ? 'destructive'
                              : p.relation === 'distant'
                                ? 'warning'
                                : 'secondary'
                        }
                      >
                        {t(`rel.${p.relation}`)}
                      </Badge>
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </>
        )}
      </div>
    </SectionPanel>
  );
}

function Suggestions({ items, name }: { items: FusionSuggestion[]; name: (i: number) => string }) {
  const t = useT(fusionMessages);
  const describe = useDescribeReason();
  if (items.length === 0) return null;
  return (
    <SectionPanel title={t('rep.suggTitle')} subtitle={t('rep.suggSubtitle')}>
      <ul className="flex flex-col gap-3">
        {items.map((s, i) => (
          <li key={`${s.kind}-${i}`} className="flex flex-col gap-1" data-suggestion={s.kind}>
            <span className="text-sm font-medium">{t(`sugg.${s.kind}`)}</span>
            {s.kind === 'knowledge_distillation' && (
              <span className="text-xs text-muted-foreground">
                {t('sugg.kdDetail', {
                  teacher: name(s.teacher),
                  student: name(s.student),
                  mode: t(`mode.${s.mode}`),
                })}
              </span>
            )}
            <span className="text-xs text-muted-foreground">
              {describe({ code: s.reason_code, message: s.reason, params: s.reason_params })}
            </span>
          </li>
        ))}
      </ul>
    </SectionPanel>
  );
}
