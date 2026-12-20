import { useState, type ReactNode } from 'react';
import {
  Binary,
  BookOpen,
  BookOpenText,
  FileText,
  FileUp,
  HardDrive,
  Layers,
  Search,
} from 'lucide-react';
import { toast } from 'sonner';

import type { DocumentInfo, Job, SearchMode, SearchResults } from '../../api/types';
import { DigestDialog, useDigestAvailable } from '../../components/DocumentDigest';
import { JobCard, useJobRunner } from '../../components/JobCard';
import { Page } from '../../components/Page';
import { useApiErrorToast } from '../../components/errors';
import { QueryView, Unavailable } from '../../components/states';
import { useJobErrorToast } from '../../components/useJobErrorToast';
import { useConnection } from '../../daemon/store';
import { useApi } from '../../hooks/useApi';
import { bytes, ms, num, sig, unixTime } from '../../lib/format';
import { useT } from '../../shared/lib/i18n';
import { Button } from '../../shared/ui/button';
import { Card, CardContent } from '../../shared/ui/card';
import { FieldError } from '../../shared/ui/field-error';
import { Input } from '../../shared/ui/input';
import { Label } from '../../shared/ui/label';
import { MetricTile } from '../../shared/ui/metric-tile';
import { SectionPanel } from '../../shared/ui/section-panel';
import { SegmentedTabs } from '../../shared/ui/segmented-tabs';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '../../shared/ui/select';
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
  TableSkeletonRows,
  TableText,
} from '../../shared/ui/table';
import { Textarea } from '../../shared/ui/textarea';
import { Tooltip, TooltipContent, TooltipTrigger } from '../../shared/ui/tooltip';
import { knowledgeMessages } from './messages';

/** Radix Select forbids `''` as a value: "all collections" is a sentinel. */
const ALL = '__all__';

type AddForm = 'file' | 'text' | 'path';

/** Documents table frame: the header stays while the rows load (§10.7 p. 7). */
function DocumentsTable({ children, actions }: { children: ReactNode; actions: boolean }) {
  const t = useT(knowledgeMessages);
  const cols = actions
    ? ['26%', '13%', '10%', '11%', '11%', '19%', '10%']
    : ['28%', '14%', '12%', '12%', '14%', '20%'];
  return (
    <Table fixed scrollBody cols={cols}>
      <TableHeader>
        <TableRow>
          <TableHead className="truncate">{t('col.source')}</TableHead>
          <TableHead className="truncate">{t('col.collection')}</TableHead>
          <TableHead className="truncate">{t('col.type')}</TableHead>
          <TableHead numeric className="truncate">
            {t('col.size')}
          </TableHead>
          <TableHead numeric className="truncate">
            {t('col.chunks')}
          </TableHead>
          <TableHead className="truncate">{t('col.updated')}</TableHead>
          {actions && (
            <TableHead>
              <span className="sr-only">{t('col.actions')}</span>
            </TableHead>
          )}
        </TableRow>
      </TableHeader>
      <TableBody>{children}</TableBody>
    </Table>
  );
}

export function KnowledgeView() {
  const t = useT(knowledgeMessages);
  const [collection, setCollection] = useState(ALL);
  const overview = useApi(
    (c, signal) => c.knowledge(collection === ALL ? undefined : collection, 500, { signal }),
    [collection],
  );
  const runner = useJobRunner((job) => {
    if (job.state === 'succeeded') toast.success(t('indexed'));
    overview.refetch();
  });
  useJobErrorToast('knowledge-job', runner.error);
  const canDigest = useDigestAvailable();
  const [reading, setReading] = useState<DocumentInfo | null>(null);
  const st = overview.data?.stats;
  const collections = st?.collections ?? [];
  const tilesLoading = !st && !overview.error;
  // The table reaches the panel's edges; the empty and error states keep the panel padding.
  const bare = overview.data ? overview.data.documents.length > 0 : !overview.error;

  return (
    <Page id="knowledge">
      {(st || tilesLoading) && (
        <div
          className="grid grid-cols-2 gap-4 xl:grid-cols-4"
          {...(tilesLoading ? { role: 'status', 'aria-label': t('loading') } : {})}
        >
          <MetricTile
            icon={FileText}
            label={t('tile.documents')}
            loading={tilesLoading}
            value={st ? num(st.documents) : null}
            hint={t('collectionsHint', { count: collections.length })}
            index={0}
          />
          <MetricTile
            icon={Layers}
            label={t('tile.chunks')}
            loading={tilesLoading}
            value={st ? num(st.chunks) : null}
            hint={
              st
                ? t('textHint', { text: bytes(st.text_bytes), raw: bytes(st.raw_bytes) })
                : undefined
            }
            index={1}
          />
          <MetricTile
            icon={Binary}
            label={t('tile.vectors')}
            loading={tilesLoading}
            value={st ? num(st.vectors) : null}
            hint={
              st
                ? st.embedder
                  ? `${st.embedder}${st.dense_ready ? '' : t('notReady')}`
                  : t('noEmbedder')
                : undefined
            }
            index={2}
          />
          <MetricTile
            icon={HardDrive}
            label={t('tile.index')}
            loading={tilesLoading}
            value={st ? bytes(st.index_bytes) : null}
            hint={t('indexHint')}
            index={3}
          />
        </div>
      )}

      <SectionPanel
        title={t('docsTitle')}
        subtitle={
          overview.data
            ? t('docsSubtitle', { tenant: overview.data.tenant })
            : t('docsSubtitleDefault')
        }
        bodyClassName={bare ? 'p-0' : 'flex flex-col'}
        actions={
          <Select value={collection} onValueChange={setCollection}>
            <SelectTrigger size="md" className="w-52" aria-label={t('collection')}>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={ALL}>{t('allCollections')}</SelectItem>
              {collections.map(([name, n]) => (
                <SelectItem key={name} value={name}>
                  {name} ({n})
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        }
      >
        <QueryView
          state={overview}
          isEmpty={(d) => d.documents.length === 0}
          skeleton={
            <DocumentsTable actions={canDigest}>
              <TableSkeletonRows columns={canDigest ? 7 : 6} rows={4} />
            </DocumentsTable>
          }
          empty={{
            icon: <BookOpen className="size-6" aria-hidden />,
            title: t('noDocsTitle'),
            description: t('noDocsDesc'),
          }}
        >
          {(d) => (
            <>
              <DocumentsTable actions={canDigest}>
                {d.documents.map((doc) => (
                  <TableRow key={doc.id}>
                    <TableCell data-selectable>
                      <TableText value={doc.source} className="font-medium" />
                      {doc.title && doc.title !== doc.source && (
                        <TableText value={doc.title} className="text-xs text-muted-foreground" />
                      )}
                    </TableCell>
                    <TableCell>
                      <TableText value={doc.collection} />
                    </TableCell>
                    <TableCell>
                      <TableText value={doc.doc_type} />
                    </TableCell>
                    <TableCell className="text-right tabular-nums">
                      {bytes(doc.raw_bytes)}
                    </TableCell>
                    <TableCell className="text-right tabular-nums">{num(doc.chunks)}</TableCell>
                    <TableCell className="tabular-nums">
                      <TableText value={unixTime(doc.updated_at)} />
                    </TableCell>
                    {canDigest && (
                      <TableCell className="text-right">
                        <Tooltip>
                          <TooltipTrigger asChild>
                            <Button
                              size="sm"
                              icon
                              variant="ghost"
                              aria-label={t('readWhole', { source: doc.source })}
                              onClick={() => setReading(doc)}
                            >
                              <BookOpenText aria-hidden />
                            </Button>
                          </TooltipTrigger>
                          <TooltipContent>{t('readWholeHint')}</TooltipContent>
                        </Tooltip>
                      </TableCell>
                    )}
                  </TableRow>
                ))}
              </DocumentsTable>
              {d.total_documents > d.documents.length && (
                <p className="border-t border-border px-4 py-3 text-xs text-muted-foreground">
                  {t('shown', { shown: d.documents.length, total: d.total_documents })}
                </p>
              )}
            </>
          )}
        </QueryView>
      </SectionPanel>

      <div className="grid gap-4 xl:grid-cols-2">
        <AddDocuments
          busy={runner.active}
          starting={runner.starting}
          collections={collections.map(([n]) => n)}
          onStart={(start) => void runner.run(start)}
        >
          {runner.job && <JobCard job={runner.job} onCancel={() => void runner.cancel()} />}
        </AddDocuments>
        <SearchPanel collections={collections.map(([n]) => n)} />
      </div>

      {reading && (
        <DigestDialog
          documentId={reading.id}
          source={reading.source}
          onClose={() => setReading(null)}
        />
      )}

      <Unavailable
        title={t('unavail.delete.title')}
        reason={t('unavail.delete.reason')}
        endpoints={[
          'DELETE /api/v1/knowledge/documents/{id}',
          'DELETE /api/v1/knowledge/collections/{name}',
        ]}
      />
    </Page>
  );
}

function AddDocuments({
  busy,
  starting,
  collections,
  onStart,
  children,
}: {
  /** A daemon job of this screen is running: its card below says so. */
  busy: boolean;
  starting: boolean;
  collections: string[];
  onStart: (start: () => Promise<Job>) => void;
  children?: ReactNode;
}) {
  const t = useT(knowledgeMessages);
  const client = useConnection((s) => s.client);
  const [form, setForm] = useState<AddForm>('file');
  const [collection, setCollection] = useState('default');
  const [text, setText] = useState('');
  const [source, setSource] = useState('');
  const [path, setPath] = useState('');
  const [file, setFile] = useState<File | null>(null);
  const [submitted, setSubmitted] = useState(false);

  const errors = {
    file: form === 'file' && !file ? t('chooseFile') : null,
    text: form === 'text' && !text.trim() ? t('enterText') : null,
    path: form === 'path' && !path.trim() ? t('enterPath') : null,
  };
  const shown = submitted ? errors : { file: null, text: null, path: null };

  return (
    <SectionPanel
      title={t('addTitle')}
      subtitle={t('addSubtitle')}
      actions={
        <SegmentedTabs
          compact
          aria-label={t('addMethod')}
          value={form}
          onChange={(v) => {
            setForm(v);
            setSubmitted(false);
          }}
          items={[
            { value: 'file', label: t('form.file') },
            { value: 'text', label: t('form.text') },
            { value: 'path', label: t('form.path') },
          ]}
        />
      }
    >
      <form
        className="flex flex-col gap-4"
        noValidate
        onSubmit={(e) => {
          e.preventDefault();
          setSubmitted(true);
          if (!client || busy) return;
          const col = collection.trim() || 'default';
          if (form === 'file') {
            if (!file) return;
            onStart(() => client.uploadDocument(file, file.name, col));
          } else if (form === 'text') {
            if (errors.text) return;
            onStart(() =>
              client.addDocument({
                collection: col,
                content: text,
                source: source.trim() || 'document.txt',
              }),
            );
          } else {
            if (errors.path) return;
            onStart(() => client.addDocument({ collection: col, path: path.trim() }));
          }
          setSubmitted(false);
        }}
      >
        <div className="flex flex-col gap-2">
          <Label htmlFor="k-col">{t('collection')}</Label>
          <Input
            id="k-col"
            list="k-cols"
            value={collection}
            onChange={(e) => setCollection(e.target.value)}
            spellCheck={false}
          />
          <datalist id="k-cols">
            {collections.map((c) => (
              <option key={c} value={c} />
            ))}
          </datalist>
        </div>
        {form === 'file' && (
          <div className="flex flex-col gap-2">
            <Label htmlFor="k-file">{t('fileLabel')}</Label>
            <Input
              id="k-file"
              type="file"
              onChange={(e) => setFile(e.target.files?.[0] ?? null)}
              aria-invalid={shown.file ? true : undefined}
            />
            <FieldError>{shown.file}</FieldError>
          </div>
        )}
        {form === 'text' && (
          <>
            <div className="flex flex-col gap-2">
              <Label htmlFor="k-src">{t('sourceLabel')}</Label>
              <Input
                id="k-src"
                value={source}
                onChange={(e) => setSource(e.target.value)}
                placeholder="document.txt"
              />
            </div>
            <div className="flex flex-col gap-2">
              <Label htmlFor="k-text">{t('textLabel')}</Label>
              <Textarea
                id="k-text"
                value={text}
                onChange={(e) => setText(e.target.value)}
                rows={5}
                aria-invalid={shown.text ? true : undefined}
              />
              <FieldError>{shown.text}</FieldError>
            </div>
          </>
        )}
        {form === 'path' && (
          <div className="flex flex-col gap-2">
            <Label htmlFor="k-path">{t('pathLabel')}</Label>
            <Input
              id="k-path"
              value={path}
              onChange={(e) => setPath(e.target.value)}
              spellCheck={false}
              placeholder="/…/docs"
              aria-invalid={shown.path ? true : undefined}
            />
            <FieldError>{shown.path}</FieldError>
          </div>
        )}
        <div className="flex items-center justify-end gap-2">
          <Button size="md" type="submit" disabled={busy && !starting} loading={starting}>
            <FileUp aria-hidden />
            {t('index')}
          </Button>
        </div>
        {children}
      </form>
    </SectionPanel>
  );
}

function SearchPanel({ collections }: { collections: string[] }) {
  const t = useT(knowledgeMessages);
  const client = useConnection((s) => s.client);
  const { show } = useApiErrorToast('knowledge-search');
  const [q, setQ] = useState('');
  const [mode, setMode] = useState<SearchMode>('hybrid');
  const [col, setCol] = useState(ALL);
  const [busy, setBusy] = useState(false);
  const [submitted, setSubmitted] = useState(false);
  const [res, setRes] = useState<SearchResults | null>(null);
  const queryError = submitted && !q.trim() ? t('enterQuery') : null;

  return (
    <SectionPanel
      title={t('searchTitle')}
      subtitle={t('searchSubtitle')}
      bodyClassName="flex flex-col gap-4"
    >
      <form
        className="flex flex-col gap-3"
        noValidate
        onSubmit={async (e) => {
          e.preventDefault();
          setSubmitted(true);
          if (!client || !q.trim()) return;
          setBusy(true);
          try {
            setRes(await client.knowledgeSearch(q.trim(), 8, col === ALL ? undefined : col, mode));
            setSubmitted(false);
          } catch (x) {
            setRes(null);
            show(x);
          } finally {
            setBusy(false);
          }
        }}
      >
        <div className="flex items-start gap-2">
          <div className="flex min-w-0 flex-1 flex-col gap-1.5">
            <Input
              size="md"
              aria-label={t('query')}
              value={q}
              onChange={(e) => setQ(e.target.value)}
              placeholder={t('query')}
              aria-invalid={queryError ? true : undefined}
            />
            <FieldError>{queryError}</FieldError>
          </div>
          <Button size="md" type="submit" loading={busy}>
            <Search aria-hidden />
            {t('find')}
          </Button>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <SegmentedTabs
            compact
            aria-label={t('searchMode')}
            value={mode}
            onChange={setMode}
            items={[
              { value: 'hybrid', label: t('mode.hybrid') },
              { value: 'bm25', label: 'BM25' },
              { value: 'dense', label: t('mode.dense') },
            ]}
          />
          <Select value={col} onValueChange={setCol}>
            <SelectTrigger size="sm" className="w-44" aria-label={t('searchCollection')}>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={ALL}>{t('allCollections')}</SelectItem>
              {collections.map((c) => (
                <SelectItem key={c} value={c}>
                  {c}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
      </form>
      {res && (
        <div className="flex flex-col gap-2" data-selectable>
          <p className="text-xs text-muted-foreground">
            {t('results', { count: res.hits.length, mode: res.mode })}
            {res.mode !== mode ? t('fallback') : ''} · {ms(res.total_ms)}
          </p>
          {res.hits.map((h) => (
            <Card key={h.chunk_id} size="sm">
              <CardContent className="flex flex-col gap-1">
                <p className="flex min-w-0 items-center gap-2 text-xs text-muted-foreground">
                  <span className="shrink-0 font-medium text-foreground">{h.source}</span>
                  {h.heading_path && <span className="truncate">› {h.heading_path}</span>}
                  <Tooltip>
                    <TooltipTrigger asChild>
                      <span
                        tabIndex={0}
                        className="ml-auto shrink-0 rounded-md tabular-nums outline-none focus-visible:ring-4 focus-visible:ring-ring/20"
                      >
                        {sig(h.score)}
                      </span>
                    </TooltipTrigger>
                    <TooltipContent>{t('scoreHint')}</TooltipContent>
                  </Tooltip>
                </p>
                <p className="line-clamp-3 text-sm">{h.text}</p>
              </CardContent>
            </Card>
          ))}
        </div>
      )}
    </SectionPanel>
  );
}
