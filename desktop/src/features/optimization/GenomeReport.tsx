import type { GenomeInspect, GenomeVerifyResult } from '../../api/platform';
import { ServerPath } from '../../components/ServerPath';
import { bytes, num } from '../../lib/format';
import { useT } from '../../shared/lib/i18n';
import { Alert, AlertDescription, AlertTitle } from '../../shared/ui/alert';
import { Badge } from '../../shared/ui/badge';
import { KeyValueList } from '../../shared/ui/key-value-list';
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
  TableText,
} from '../../shared/ui/table';
import { CircleCheck, CircleX } from 'lucide-react';
import { optimizationMessages } from './messages';

const KV_COLS = 'grid-cols-[12rem_1fr]';

/**
 * Contents of a `.jng` set as the daemon reads them (`GET /genome/inspect`): container header,
 * volumes, measured bits per parameter, per-codec totals, sections and tensors. The tensor
 * list is capped by the daemon (first 4096) — the cap is stated, not hidden.
 */
export function GenomeReport({ data }: { data: GenomeInspect }) {
  const t = useT(optimizationMessages);
  return (
    <div className="flex flex-col gap-6" data-genome={data.model}>
      <KeyValueList
        className={KV_COLS}
        items={[
          [t('inspect.version'), data.version],
          [
            t('inspect.uuid'),
            <code key="u" className="font-mono text-xs break-all">
              {data.set_uuid}
            </code>,
          ],
          [
            t('inspect.digest'),
            <code key="d" className="font-mono text-xs break-all">
              {data.set_digest}
            </code>,
          ],
          [t('inspect.writer'), data.writer],
          [
            t('inspect.volumes', { count: data.volumes.length }),
            <ul key="v" className="flex flex-col gap-1">
              {data.volumes.map((v) => (
                <li key={v}>
                  <ServerPath path={v} />
                </li>
              ))}
            </ul>,
          ],
          [t('inspect.totalBytes'), bytes(data.total_bytes)],
          [t('inspect.tensorCount'), num(data.tensor_count)],
          [t('inspect.params'), num(data.logical_params)],
          [t('inspect.bits'), num(data.effective_bits_per_param, 2)],
        ]}
      />
      <p className="text-xs text-muted-foreground">{t('inspect.bitsNote')}</p>

      <section className="flex flex-col gap-2" aria-label={t('inspect.codecs')}>
        <h3 className="text-sm font-semibold">{t('inspect.codecs')}</h3>
        <Table fixed cols={['28%', '16%', '20%', '18%', '18%']} data-table="codecs">
          <TableHeader>
            <TableRow>
              <TableHead>{t('col.codec')}</TableHead>
              <TableHead numeric>{t('col.tensors')}</TableHead>
              <TableHead numeric>{t('col.params')}</TableHead>
              <TableHead numeric>{t('col.stored')}</TableHead>
              <TableHead numeric>{t('col.bits')}</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {data.codecs.map((c) => (
              <TableRow key={c.codec}>
                <TableCell className="font-mono text-xs" data-selectable>
                  <TableText value={c.codec} />
                </TableCell>
                <TableCell className="text-right tabular-nums">{num(c.tensors)}</TableCell>
                <TableCell className="text-right tabular-nums">{num(c.params)}</TableCell>
                <TableCell className="text-right tabular-nums">{bytes(c.stored_bytes)}</TableCell>
                <TableCell className="text-right tabular-nums">
                  {num(c.bits_per_param, 2)}
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </section>

      <section className="flex flex-col gap-2" aria-label={t('inspect.sections')}>
        <h3 className="text-sm font-semibold">{t('inspect.sections')}</h3>
        <Table fixed cols={['30%', '30%', '22%', '18%']} data-table="sections">
          <TableHeader>
            <TableRow>
              <TableHead>{t('col.kind')}</TableHead>
              <TableHead>{t('col.name')}</TableHead>
              <TableHead>{t('col.flags')}</TableHead>
              <TableHead numeric>{t('col.size')}</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {data.sections.map((s, i) => (
              <TableRow key={`${s.kind}-${s.name ?? ''}-${i}`}>
                <TableCell className="font-mono text-xs" data-selectable>
                  <TableText value={`${s.kind_name} (${s.kind})`} />
                </TableCell>
                <TableCell data-selectable>
                  <TableText value={s.name} />
                </TableCell>
                <TableCell>
                  <span className="flex flex-wrap gap-1">
                    {s.required && <Badge variant="secondary">{t('section.required')}</Badge>}
                    {!s.known && <Badge variant="warning">{t('section.unknown')}</Badge>}
                  </span>
                </TableCell>
                <TableCell className="text-right tabular-nums">{bytes(s.bytes)}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </section>

      <section className="flex flex-col gap-2" aria-label={t('inspect.tensors')}>
        <h3 className="text-sm font-semibold">{t('inspect.tensors')}</h3>
        {data.tensors_truncated && (
          <p className="text-xs text-muted-foreground">
            {t('inspect.truncated', { shown: data.tensors.length, total: data.tensor_count })}
          </p>
        )}
        <Table
          fixed
          scrollBody
          cols={['34%', '16%', '18%', '12%', '10%', '10%']}
          data-table="tensors"
        >
          <TableHeader>
            <TableRow>
              <TableHead>{t('col.tensor')}</TableHead>
              <TableHead>{t('col.codec')}</TableHead>
              <TableHead>{t('col.shape')}</TableHead>
              <TableHead numeric>{t('col.stored')}</TableHead>
              <TableHead numeric>{t('col.bits')}</TableHead>
              <TableHead numeric>{t('col.corrections')}</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody className="max-h-96">
            {data.tensors.map((x) => (
              <TableRow key={x.name}>
                <TableCell className="font-mono text-xs" data-selectable>
                  <TableText value={x.name} />
                </TableCell>
                <TableCell className="font-mono text-xs" data-selectable>
                  <TableText value={x.codec} />
                </TableCell>
                <TableCell className="font-mono text-xs" data-selectable>
                  <TableText
                    value={`[${x.shape.join(', ')}]${x.source_dtype ? ` ${x.source_dtype}` : ''}`}
                  />
                </TableCell>
                <TableCell className="text-right tabular-nums">{bytes(x.stored_bytes)}</TableCell>
                <TableCell className="text-right tabular-nums">
                  {num(x.effective_bits, 2)}
                </TableCell>
                <TableCell className="text-right tabular-nums">{x.corrections}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </section>
    </div>
  );
}

/** Result of a `genome_verify` job: a full read of a `.jng` set, or a sha256 check for others. */
export function VerifyResult({ result }: { result: GenomeVerifyResult }) {
  const t = useT(optimizationMessages);
  if ('report' in result) {
    const r = result.report;
    return (
      <Alert variant={result.ok ? 'success' : 'destructive'} data-verify={result.ok ? 'ok' : 'bad'}>
        {result.ok ? <CircleCheck aria-hidden /> : <CircleX aria-hidden />}
        <AlertTitle>
          {result.ok
            ? t('verify.jngOk', { id: result.model })
            : t('verify.jngBad', { id: result.model })}
        </AlertTitle>
        <AlertDescription>
          <p>
            {t('verify.read', {
              size: bytes(r.bytes_read),
              blobs: num(r.blobs_checked),
              digest: r.digest_ok ? t('verify.digestOk') : t('verify.digestBad'),
            })}
          </p>
          {r.damaged.length > 0 && (
            <ul className="list-disc pl-5">
              {r.damaged.map((d, i) => (
                <li key={`${d.item}-${i}`}>
                  <code className="font-mono text-xs" data-selectable>
                    {d.item}
                  </code>
                  : {d.message}
                </li>
              ))}
            </ul>
          )}
        </AlertDescription>
      </Alert>
    );
  }
  return (
    <Alert variant={result.ok ? 'success' : 'destructive'} data-verify={result.ok ? 'ok' : 'bad'}>
      {result.ok ? <CircleCheck aria-hidden /> : <CircleX aria-hidden />}
      <AlertTitle>
        {result.ok
          ? t('verify.shaOk', { id: result.model })
          : t('verify.shaBad', { id: result.model })}
      </AlertTitle>
      {!result.ok && 'error' in result && (
        <AlertDescription>
          <p>{result.error}</p>
        </AlertDescription>
      )}
    </Alert>
  );
}
