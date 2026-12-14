import { useState, type ReactNode } from 'react';
import { Binary, BookOpen, FileText, FileUp, HardDrive, Layers, Search } from 'lucide-react';
import { toast } from 'sonner';

import type { Job, SearchMode, SearchResults } from '../../api/types';
import { JobCard, useJobRunner } from '../../components/JobCard';
import { Page } from '../../components/Page';
import { useApiErrorToast } from '../../components/errors';
import { QueryView, Unavailable } from '../../components/states';
import { useJobErrorToast } from '../../components/useJobErrorToast';
import { useConnection } from '../../daemon/store';
import { useApi } from '../../hooks/useApi';
import { bytes, ms, num, sig, unixTime } from '../../lib/format';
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

/** Radix Select forbids `''` as a value: "all collections" is a sentinel. */
const ALL = '__all__';

type AddForm = 'file' | 'text' | 'path';

/** Documents table frame: the header stays while the rows load (§10.7 p. 7). */
function DocumentsTable({ children }: { children: ReactNode }) {
  return (
    <Table fixed scrollBody cols={['28%', '14%', '12%', '12%', '14%', '20%']}>
      <TableHeader>
        <TableRow>
          <TableHead className="truncate">Источник</TableHead>
          <TableHead className="truncate">Коллекция</TableHead>
          <TableHead className="truncate">Тип</TableHead>
          <TableHead numeric className="truncate">
            Размер
          </TableHead>
          <TableHead numeric className="truncate">
            Фрагменты
          </TableHead>
          <TableHead className="truncate">Обновлён</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>{children}</TableBody>
    </Table>
  );
}

export function KnowledgeView() {
  const [collection, setCollection] = useState(ALL);
  const overview = useApi(
    (c, signal) => c.knowledge(collection === ALL ? undefined : collection, 500, { signal }),
    [collection],
  );
  const runner = useJobRunner((job) => {
    if (job.state === 'succeeded') toast.success('Документы проиндексированы');
    overview.refetch();
  });
  useJobErrorToast('knowledge-job', runner.error);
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
          {...(tilesLoading ? { role: 'status', 'aria-label': 'Загрузка' } : {})}
        >
          <MetricTile
            icon={FileText}
            label="Документы"
            loading={tilesLoading}
            value={st ? num(st.documents) : null}
            hint={`коллекций ${collections.length}`}
            index={0}
          />
          <MetricTile
            icon={Layers}
            label="Фрагменты"
            loading={tilesLoading}
            value={st ? num(st.chunks) : null}
            hint={st ? `текст ${bytes(st.text_bytes)} из ${bytes(st.raw_bytes)}` : undefined}
            index={1}
          />
          <MetricTile
            icon={Binary}
            label="Векторы"
            loading={tilesLoading}
            value={st ? num(st.vectors) : null}
            hint={
              st
                ? st.embedder
                  ? `${st.embedder}${st.dense_ready ? '' : ' · не готов'}`
                  : 'без эмбеддера: BM25'
                : undefined
            }
            index={2}
          />
          <MetricTile
            icon={HardDrive}
            label="Индекс на диске"
            loading={tilesLoading}
            value={st ? bytes(st.index_bytes) : null}
            hint="kn_*, все арендаторы"
            index={3}
          />
        </div>
      )}

      <SectionPanel
        title="Документы"
        subtitle={
          overview.data
            ? `Арендатор ${overview.data.tenant}; документы — недоверенные данные, извлекаются с лимитами`
            : 'Документы базы знаний'
        }
        bodyClassName={bare ? 'p-0' : 'flex flex-col'}
        actions={
          <Select value={collection} onValueChange={setCollection}>
            <SelectTrigger size="md" className="w-52" aria-label="Коллекция">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={ALL}>Все коллекции</SelectItem>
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
            <DocumentsTable>
              <TableSkeletonRows columns={6} rows={4} />
            </DocumentsTable>
          }
          empty={{
            icon: <BookOpen className="size-6" aria-hidden />,
            title: 'Документов нет',
            description:
              'Добавьте файл, текст или каталог ниже — индексация пойдёт задачей демона.',
          }}
        >
          {(d) => (
            <>
              <DocumentsTable>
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
                  </TableRow>
                ))}
              </DocumentsTable>
              {d.total_documents > d.documents.length && (
                <p className="border-t border-border px-4 py-3 text-xs text-muted-foreground">
                  Показано {d.documents.length} из {d.total_documents}.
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

      <Unavailable
        title="Удаление документов и коллекций"
        reason="API пока умеет только добавлять и искать; удалить документ или коллекцию из Desktop нельзя."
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
  const client = useConnection((s) => s.client);
  const [form, setForm] = useState<AddForm>('file');
  const [collection, setCollection] = useState('default');
  const [text, setText] = useState('');
  const [source, setSource] = useState('');
  const [path, setPath] = useState('');
  const [file, setFile] = useState<File | null>(null);
  const [submitted, setSubmitted] = useState(false);

  const errors = {
    file: form === 'file' && !file ? 'Выберите файл' : null,
    text: form === 'text' && !text.trim() ? 'Введите текст' : null,
    path: form === 'path' && !path.trim() ? 'Укажите путь' : null,
  };
  const shown = submitted ? errors : { file: null, text: null, path: null };

  return (
    <SectionPanel
      title="Добавить и проиндексировать"
      subtitle="Файл с этого компьютера, текст или путь на машине демона (внутри knowledge.ingest_roots)"
      actions={
        <SegmentedTabs
          compact
          aria-label="Способ добавления"
          value={form}
          onChange={(v) => {
            setForm(v);
            setSubmitted(false);
          }}
          items={[
            { value: 'file', label: 'Файл' },
            { value: 'text', label: 'Текст' },
            { value: 'path', label: 'Путь' },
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
          <Label htmlFor="k-col">Коллекция</Label>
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
            <Label htmlFor="k-file">Файл (txt, md, html, docx, pdf…)</Label>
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
              <Label htmlFor="k-src">Имя источника</Label>
              <Input
                id="k-src"
                value={source}
                onChange={(e) => setSource(e.target.value)}
                placeholder="document.txt"
              />
            </div>
            <div className="flex flex-col gap-2">
              <Label htmlFor="k-text">Текст</Label>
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
            <Label htmlFor="k-path">Файл или каталог на машине демона</Label>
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
            Индексировать
          </Button>
        </div>
        {children}
      </form>
    </SectionPanel>
  );
}

function SearchPanel({ collections }: { collections: string[] }) {
  const client = useConnection((s) => s.client);
  const { show } = useApiErrorToast('knowledge-search');
  const [q, setQ] = useState('');
  const [mode, setMode] = useState<SearchMode>('hybrid');
  const [col, setCol] = useState(ALL);
  const [busy, setBusy] = useState(false);
  const [submitted, setSubmitted] = useState(false);
  const [res, setRes] = useState<SearchResults | null>(null);
  const queryError = submitted && !q.trim() ? 'Введите запрос' : null;

  return (
    <SectionPanel
      title="Поиск"
      subtitle="Гибридный поиск (BM25 + векторы) по базе знаний, как его видит маршрут RETRIEVAL"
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
              aria-label="Запрос"
              value={q}
              onChange={(e) => setQ(e.target.value)}
              placeholder="Запрос"
              aria-invalid={queryError ? true : undefined}
            />
            <FieldError>{queryError}</FieldError>
          </div>
          <Button size="md" type="submit" loading={busy}>
            <Search aria-hidden />
            Найти
          </Button>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <SegmentedTabs
            compact
            aria-label="Режим поиска"
            value={mode}
            onChange={setMode}
            items={[
              { value: 'hybrid', label: 'Гибрид' },
              { value: 'bm25', label: 'BM25' },
              { value: 'dense', label: 'Векторы' },
            ]}
          />
          <Select value={col} onValueChange={setCol}>
            <SelectTrigger size="sm" className="w-44" aria-label="Коллекция поиска">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={ALL}>Все коллекции</SelectItem>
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
            {res.hits.length} результатов · режим {res.mode}
            {res.mode !== mode ? ' (запасной: векторы не готовы)' : ''} · {ms(res.total_ms)}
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
                    <TooltipContent>Итоговый балл (RRF, BM25 или реранкер)</TooltipContent>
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
