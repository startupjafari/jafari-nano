import { Boxes } from 'lucide-react';

import type { FusionMergeResult } from '../../api/platform';
import { useUi } from '../../app/ui-store';
import { CombinedLicense } from '../../components/License';
import { ServerPath } from '../../components/ServerPath';
import { bytes, ms, num } from '../../lib/format';
import { useT } from '../../shared/lib/i18n';
import { Badge } from '../../shared/ui/badge';
import { Button } from '../../shared/ui/button';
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
import { methodLabel } from './AnalysisReport';
import { fusionMessages } from './messages';

function NameList({ title, items }: { title: string; items: string[] }) {
  if (items.length === 0) return null;
  return (
    <div className="flex flex-col gap-1">
      <p className="text-xs font-medium">{title}</p>
      <ul className="flex flex-col gap-1">
        {items.map((n) => (
          <li key={n} className="truncate font-mono text-xs" data-selectable title={n}>
            {n}
          </li>
        ))}
      </ul>
    </div>
  );
}

/** The finished merge: registered model, validation, files with hashes, timings, license. */
export function MergeResult({ result }: { result: FusionMergeResult }) {
  const t = useT(fusionMessages);
  const go = useUi((s) => s.go);
  const { model, merge } = result;
  const v = merge.validation;
  const yn = (ok: boolean) => (
    <Badge variant={ok ? 'success' : 'destructive'}>{ok ? t('yes') : t('no')}</Badge>
  );
  return (
    <div className="flex flex-col gap-4" data-merge-result="">
      <div className="grid gap-4 lg:grid-cols-2">
        <SectionPanel
          title={t('res.title')}
          subtitle={t('res.subtitle')}
          actions={
            <Button size="sm" variant="outline" onClick={() => go('models')}>
              <Boxes aria-hidden />
              {t('res.openModels')}
            </Button>
          }
        >
          <KeyValueList
            items={[
              [
                t('res.id'),
                <span key="id" className="font-mono text-xs" data-selectable>
                  {model.spec.id}
                </span>,
              ],
              [t('merge.displayName'), model.spec.display_name],
              [t('res.method'), methodLabel(t, merge.method)],
              [t('res.path'), model.path ? <ServerPath key="p" path={model.path} /> : null],
            ]}
          />
        </SectionPanel>
        <SectionPanel
          title={t('res.validation')}
          subtitle={t('res.tensorsChecked') + ': ' + num(v.tensors_checked)}
          actions={
            <Badge variant={v.ok ? 'success' : 'destructive'}>
              {v.ok ? t('res.ok') : t('res.failed')}
            </Badge>
          }
        >
          <div className="flex flex-col gap-3">
            <KeyValueList
              items={[
                [t('res.configOk'), yn(v.config_ok)],
                [t('res.layerCountOk'), yn(v.layer_count_ok)],
                [t('res.tokenizerPresent'), yn(v.tokenizer_present)],
              ]}
            />
            <NameList title={t('res.errors')} items={v.errors} />
            <NameList title={t('res.missing')} items={v.missing_tensors} />
            <NameList title={t('res.unexpected')} items={v.unexpected_tensors} />
            <NameList title={t('res.nonfinite')} items={v.nonfinite_tensors} />
            <NameList title={t('res.normMismatch')} items={v.norm_mismatches} />
          </div>
        </SectionPanel>
      </div>
      {v.suspicious_norms.length > 0 && (
        <SectionPanel
          title={t('res.suspicious')}
          subtitle={t('res.validation')}
          bodyClassName="p-0"
        >
          <Table fixed cols={['46%', '18%', '18%', '18%']}>
            <TableHeader>
              <TableRow>
                <TableHead>{t('res.suspTensor')}</TableHead>
                <TableHead numeric>{t('res.suspOut')}</TableHead>
                <TableHead numeric>{t('res.suspMin')}</TableHead>
                <TableHead numeric>{t('res.suspMax')}</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {v.suspicious_norms.map((s) => (
                <TableRow key={s.name}>
                  <TableCell className="truncate font-mono text-xs" title={s.name}>
                    {s.name}
                  </TableCell>
                  <TableCell className="text-right tabular-nums">{num(s.out_norm, 2)}</TableCell>
                  <TableCell className="text-right tabular-nums">{num(s.min_input, 2)}</TableCell>
                  <TableCell className="text-right tabular-nums">{num(s.max_input, 2)}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </SectionPanel>
      )}
      <div className="grid gap-4 lg:grid-cols-2">
        <SectionPanel title={t('res.files')} subtitle={model.spec.id} bodyClassName="p-0">
          <Table fixed cols={['34%', '18%', '48%']}>
            <TableHeader>
              <TableRow>
                <TableHead>{t('res.file')}</TableHead>
                <TableHead numeric>{t('res.size')}</TableHead>
                <TableHead>{t('res.sha')}</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {merge.files.map((f) => (
                <TableRow key={f.name}>
                  <TableCell className="truncate font-mono text-xs" title={f.name}>
                    {f.name}
                  </TableCell>
                  <TableCell className="text-right tabular-nums">{bytes(f.bytes)}</TableCell>
                  <TableCell
                    className="truncate font-mono text-xs"
                    title={f.sha256}
                    data-selectable
                  >
                    {f.sha256}
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </SectionPanel>
        <SectionPanel title={t('res.timings')} subtitle={ms(merge.timings.total_ms)}>
          <KeyValueList
            items={[
              [t('res.tOpen'), ms(merge.timings.open_ms)],
              [t('res.tAnalysis'), ms(merge.timings.analysis_ms)],
              [t('res.tMerge'), ms(merge.timings.merge_ms)],
              [t('res.tValidate'), ms(merge.timings.validate_ms)],
              [t('res.tHash'), ms(merge.timings.hash_ms)],
              [t('res.tTotal'), ms(merge.timings.total_ms)],
            ]}
          />
        </SectionPanel>
      </div>
      <SectionPanel title={t('res.license')} subtitle={t('lic.subtitle')}>
        <CombinedLicense license={merge.license} />
      </SectionPanel>
    </div>
  );
}
