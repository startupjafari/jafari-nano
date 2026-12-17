import { useState } from 'react';
import { Boxes, RefreshCw, ScanSearch } from 'lucide-react';

import type { FusionCompatibilityReport } from '../../api/platform';
import type { ModelStatus } from '../../api/types';
import { useUi } from '../../app/ui-store';
import { useApiErrorToast } from '../../components/errors';
import { Page } from '../../components/Page';
import { QueryView } from '../../components/states';
import { useConnection } from '../../daemon/store';
import { useApi } from '../../hooks/useApi';
import { useT, type Translate } from '../../shared/lib/i18n';
import { Alert, AlertDescription } from '../../shared/ui/alert';
import { Badge } from '../../shared/ui/badge';
import { Button } from '../../shared/ui/button';
import { Checkbox } from '../../shared/ui/checkbox';
import { Label } from '../../shared/ui/label';
import { SectionPanel } from '../../shared/ui/section-panel';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '../../shared/ui/select';
import { Skeleton } from '../../shared/ui/skeleton';
import { AnalysisReport } from './AnalysisReport';
import { MergePanel } from './MergePanel';
import { fusionMessages } from './messages';

type T = Translate<typeof fusionMessages.ru>;

const MAX_MODELS = 8;
const NO_BASE = '__none__';

/** Why a registered model cannot take part in a merge, or null. */
export function notMergeable(t: T, m: ModelStatus): string | null {
  if (m.record.spec.format !== 'safetensors')
    return t('select.notMergeable', { format: m.record.spec.format });
  if (!m.record.path) return t('select.noPath');
  return null;
}

interface Analysis {
  ids: string[];
  base: string | null;
  report: FusionCompatibilityReport;
}

/**
 * Model Fusion: pick 2..8 registered safetensors models (+ optional base) → compatibility
 * analysis (`POST /fusion/analyze`) → method and parameters → license → merge job
 * (`POST /fusion/merge`) → the registered result with its validation report.
 */
export function FusionView() {
  const t = useT(fusionMessages);
  const go = useUi((s) => s.go);
  const client = useConnection((s) => s.client);
  const { show } = useApiErrorToast('fusion-analyze');
  const models = useApi((c, signal) => c.models({ signal }), []);
  const [selected, setSelected] = useState<string[]>([]);
  const [base, setBase] = useState<string | null>(null);
  const [similarity, setSimilarity] = useState(true);
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [analyzing, setAnalyzing] = useState(false);

  const stale =
    analysis !== null &&
    (analysis.ids.join('\n') !== selected.join('\n') || analysis.base !== base);

  function toggle(id: string, on: boolean) {
    setSelected((s) => (on ? (s.includes(id) ? s : [...s, id]) : s.filter((x) => x !== id)));
    if (!on && base === id) setBase(null);
  }

  async function analyze() {
    if (!client || selected.length < 2 || selected.length > MAX_MODELS) return;
    setAnalyzing(true);
    const ids = [...selected];
    try {
      const report = await client.fusionAnalyze({
        models: ids,
        ...(base ? { base } : {}),
        similarity,
      });
      setAnalysis({ ids, base, report });
    } catch (e) {
      show(e);
    } finally {
      setAnalyzing(false);
    }
  }

  const count = selected.length;
  return (
    <Page
      id="fusion"
      actions={
        <Button size="md" variant="outline" onClick={models.refetch}>
          <RefreshCw aria-hidden />
          {t('refresh')}
        </Button>
      }
    >
      <SectionPanel
        title={t('select.title')}
        subtitle={t('select.subtitle')}
        actions={
          <Badge variant={count >= 2 && count <= MAX_MODELS ? 'info' : 'secondary'}>
            {t('select.count', { count })}
          </Badge>
        }
      >
        <QueryView
          state={models}
          isEmpty={(d) => d.length === 0}
          skeleton={
            <div className="grid gap-3 md:grid-cols-2">
              {[0, 1, 2, 3].map((i) => (
                <Skeleton key={i} className="h-14 rounded-lg" />
              ))}
            </div>
          }
          empty={{
            icon: <Boxes className="size-6" aria-hidden />,
            title: t('select.empty'),
            description: t('select.emptyDesc'),
            action: (
              <Button variant="outline" size="md" onClick={() => go('models')}>
                {t('select.openModels')}
              </Button>
            ),
          }}
        >
          {(list) => (
            <div className="flex flex-col gap-4">
              <ul className="grid gap-3 md:grid-cols-2" data-fusion-models="">
                {list.map((m) => {
                  const id = m.record.spec.id;
                  const why = notMergeable(t, m);
                  const checked = selected.includes(id);
                  const full = !checked && count >= MAX_MODELS;
                  return (
                    <li
                      key={id}
                      className="flex items-start gap-3 rounded-lg border p-3"
                      data-model={id}
                      data-mergeable={why ? 'false' : 'true'}
                    >
                      <Checkbox
                        id={`fusion-pick-${id}`}
                        checked={checked}
                        disabled={why !== null || full}
                        onCheckedChange={(v) => toggle(id, v === true)}
                        className="mt-0.5"
                      />
                      <div className="flex min-w-0 flex-1 flex-col gap-1">
                        <Label htmlFor={`fusion-pick-${id}`} className="truncate">
                          {m.record.spec.display_name}
                        </Label>
                        <span
                          className="truncate font-mono text-xs text-muted-foreground"
                          data-selectable
                        >
                          {id}
                        </span>
                        {why ? (
                          <span className="text-xs text-muted-foreground">{why}</span>
                        ) : full ? (
                          <span className="text-xs text-muted-foreground">
                            {t('select.tooMany')}
                          </span>
                        ) : null}
                      </div>
                      <Badge variant="outline">{m.record.spec.format}</Badge>
                    </li>
                  );
                })}
              </ul>
              <div className="grid items-start gap-4 md:grid-cols-2">
                <div className="flex flex-col gap-1.5">
                  <Label htmlFor="fusion-base">{t('select.base')}</Label>
                  <Select
                    value={base ?? NO_BASE}
                    onValueChange={(v) => setBase(v === NO_BASE ? null : v)}
                  >
                    <SelectTrigger id="fusion-base" className="w-full">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value={NO_BASE}>{t('select.baseNone')}</SelectItem>
                      {selected.map((id) => (
                        <SelectItem key={id} value={id}>
                          {id}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                  <p className="text-xs text-muted-foreground">{t('select.baseHint')}</p>
                </div>
                <div className="flex flex-col gap-1.5">
                  <div className="flex items-center gap-2">
                    <Checkbox
                      id="fusion-similarity"
                      checked={similarity}
                      onCheckedChange={(v) => setSimilarity(v === true)}
                    />
                    <Label htmlFor="fusion-similarity">{t('select.similarity')}</Label>
                  </div>
                  <p className="text-xs text-muted-foreground">{t('select.similarityHint')}</p>
                </div>
              </div>
              <div className="flex flex-wrap items-center justify-end gap-3">
                {count < 2 && (
                  <span className="mr-auto text-xs text-muted-foreground">
                    {t('select.needTwo')}
                  </span>
                )}
                <Button
                  onClick={() => void analyze()}
                  loading={analyzing}
                  disabled={count < 2 || count > MAX_MODELS}
                >
                  <ScanSearch aria-hidden />
                  {t('select.analyze')}
                </Button>
              </div>
            </div>
          )}
        </QueryView>
      </SectionPanel>

      {analysis && stale && (
        <Alert variant="warning">
          <ScanSearch aria-hidden />
          <AlertDescription>{t('select.stale')}</AlertDescription>
        </Alert>
      )}
      {analysis && !stale && (
        <>
          <AnalysisReport report={analysis.report} ids={analysis.ids} />
          <MergePanel
            key={`${analysis.ids.join('\n')}|${analysis.base ?? ''}`}
            report={analysis.report}
            ids={analysis.ids}
            base={analysis.base}
          />
        </>
      )}
    </Page>
  );
}
