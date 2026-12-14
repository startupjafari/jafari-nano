import { useRef, useState, type ReactNode } from 'react';
import { BookOpen, FileUp, Search } from 'lucide-react';
import { toast } from 'sonner';

import { describeError } from '../../api/errors';
import type { Job, SearchMode, SearchResults } from '../../api/types';
import { JobCard, useJobRunner } from '../../components/JobCard';
import { Page, PageGrid, SPAN } from '../../components/Page';
import { Stat, Table } from '../../components/data';
import { ErrorState, QueryView, Unavailable } from '../../components/states';
import { useConnection } from '../../daemon/store';
import { useApi } from '../../hooks/useApi';
import { bytes, ms, num, sig, unixTime } from '../../lib/format';
import { Button } from '../../shared/ui/button';
import { Input } from '../../shared/ui/input';
import { Label } from '../../shared/ui/label';
import { SectionPanel } from '../../shared/ui/section-panel';
import { SegmentedTabs } from '../../shared/ui/segmented-tabs';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '../../shared/ui/select';
import { Textarea } from '../../shared/ui/textarea';

/** Radix Select forbids `''` as a value: "all collections" is a sentinel. */
const ALL = '__all__';

type AddForm = 'file' | 'text' | 'path';

export function KnowledgeView() {
  const client = useConnection((s) => s.client);
  const [collection, setCollection] = useState(ALL);
  const overview = useApi(
    (c, signal) => c.knowledge(collection === ALL ? undefined : collection, 500, { signal }),
    [collection],
  );
  const runner = useJobRunner((job) => {
    if (job.state === 'succeeded') toast.success('Документы проиндексированы');
    overview.refetch();
  });
  const st = overview.data?.stats;
  const collections = st?.collections ?? [];

  return (
    <Page id="knowledge">
      <PageGrid>
        {st ? (
          <>
            <Stat
              className={SPAN.quarter}
              label="Документы"
              value={num(st.documents)}
              caption={`коллекций ${collections.length}`}
            />
            <Stat
              className={SPAN.quarter}
              label="Фрагменты"
              value={num(st.chunks)}
              caption={`текст ${bytes(st.text_bytes)} из ${bytes(st.raw_bytes)}`}
            />
            <Stat
              className={SPAN.quarter}
              label="Векторы"
              value={num(st.vectors)}
              caption={
                st.embedder
                  ? `${st.embedder}${st.dense_ready ? '' : ' · не готов'}`
                  : 'эмбеддер не установлен: только BM25'
              }
            />
            <Stat
              className={SPAN.quarter}
              label="Индекс на диске"
              value={bytes(st.index_bytes)}
              caption="все таблицы kn_* (все арендаторы)"
            />
          </>
        ) : null}

        <SectionPanel
          className={SPAN.full}
          title="Документы"
          subtitle={
            overview.data
              ? `Арендатор ${overview.data.tenant}; документы — недоверенные данные, извлекаются с лимитами`
              : 'Документы базы знаний'
          }
          bodyClassName="px-2 py-1"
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
            empty={{
              icon: <BookOpen className="size-5" />,
              title: 'Документов нет',
              description:
                'Добавьте файл, текст или каталог ниже — индексация пойдёт задачей демона.',
            }}
          >
            {(d) => (
              <>
                <Table
                  head={['Источник', 'Коллекция', 'Тип', 'Размер', 'Фрагменты', 'Обновлён']}
                  rows={d.documents.map((doc) => [
                    <span
                      key="s"
                      className="font-medium"
                      title={doc.title ?? undefined}
                      data-selectable
                    >
                      {doc.source}
                    </span>,
                    doc.collection,
                    doc.doc_type,
                    bytes(doc.raw_bytes),
                    num(doc.chunks),
                    unixTime(doc.updated_at),
                  ])}
                />
                {d.total_documents > d.documents.length && (
                  <p className="px-2 py-2 text-caption text-muted-foreground">
                    Показано {d.documents.length} из {d.total_documents}.
                  </p>
                )}
              </>
            )}
          </QueryView>
        </SectionPanel>

        <AddDocuments
          className={SPAN.half}
          disabled={!client || runner.active}
          collections={collections.map(([n]) => n)}
          onStart={(start) => void runner.run(start)}
        >
          {runner.job && <JobCard job={runner.job} onCancel={() => void runner.cancel()} />}
          {runner.error ? <ErrorState error={runner.error} compact /> : null}
        </AddDocuments>

        <SearchPanel className={SPAN.half} collections={collections.map(([n]) => n)} />

        <Unavailable
          className={SPAN.full}
          title="Удаление документов и коллекций"
          reason="API пока умеет только добавлять и искать; удалить документ или коллекцию из Desktop нельзя."
          endpoints={[
            'DELETE /api/v1/knowledge/documents/{id}',
            'DELETE /api/v1/knowledge/collections/{name}',
          ]}
        />
      </PageGrid>
    </Page>
  );
}

function AddDocuments({
  className,
  disabled,
  collections,
  onStart,
  children,
}: {
  className?: string;
  disabled: boolean;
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
  const fileRef = useRef<HTMLInputElement>(null);

  return (
    <SectionPanel
      className={className}
      title="Добавить и проиндексировать"
      subtitle="Файл с этого компьютера, текст или путь на машине демона (внутри knowledge.ingest_roots)"
      actions={
        <SegmentedTabs
          compact
          aria-label="Способ добавления"
          value={form}
          onChange={setForm}
          items={[
            { value: 'file', label: 'Файл' },
            { value: 'text', label: 'Текст' },
            { value: 'path', label: 'Путь' },
          ]}
        />
      }
    >
      <form
        className="grid gap-3"
        onSubmit={(e) => {
          e.preventDefault();
          if (!client) return;
          const col = collection.trim() || 'default';
          if (form === 'file') {
            const f = fileRef.current?.files?.[0];
            if (!f) return toast.error('Выберите файл');
            onStart(() => client.uploadDocument(f, f.name, col));
          } else if (form === 'text') {
            if (!text.trim()) return toast.error('Введите текст');
            onStart(() =>
              client.addDocument({
                collection: col,
                content: text,
                source: source.trim() || 'document.txt',
              }),
            );
          } else {
            if (!path.trim()) return toast.error('Укажите путь');
            onStart(() => client.addDocument({ collection: col, path: path.trim() }));
          }
        }}
      >
        <div className="grid gap-1">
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
          <div className="grid gap-1">
            <Label htmlFor="k-file">Файл (txt, md, html, docx, pdf…)</Label>
            <Input id="k-file" ref={fileRef} type="file" className="h-auto py-1" />
          </div>
        )}
        {form === 'text' && (
          <>
            <div className="grid gap-1">
              <Label htmlFor="k-src">Имя источника</Label>
              <Input
                id="k-src"
                value={source}
                onChange={(e) => setSource(e.target.value)}
                placeholder="document.txt"
              />
            </div>
            <div className="grid gap-1">
              <Label htmlFor="k-text">Текст</Label>
              <Textarea
                id="k-text"
                value={text}
                onChange={(e) => setText(e.target.value)}
                rows={5}
              />
            </div>
          </>
        )}
        {form === 'path' && (
          <div className="grid gap-1">
            <Label htmlFor="k-path">Файл или каталог на машине демона</Label>
            <Input
              id="k-path"
              value={path}
              onChange={(e) => setPath(e.target.value)}
              spellCheck={false}
              placeholder="/…/docs"
            />
          </div>
        )}
        <div>
          <Button size="md" type="submit" disabled={disabled}>
            <FileUp aria-hidden />
            Индексировать
          </Button>
        </div>
        {children}
      </form>
    </SectionPanel>
  );
}

function SearchPanel({ className, collections }: { className?: string; collections: string[] }) {
  const client = useConnection((s) => s.client);
  const [q, setQ] = useState('');
  const [mode, setMode] = useState<SearchMode>('hybrid');
  const [col, setCol] = useState(ALL);
  const [busy, setBusy] = useState(false);
  const [res, setRes] = useState<SearchResults | null>(null);
  const [err, setErr] = useState<unknown>(null);

  return (
    <SectionPanel
      className={className}
      title="Поиск"
      subtitle="Гибридный поиск (BM25 + векторы) по базе знаний, как его видит маршрут RETRIEVAL"
    >
      <form
        className="flex flex-col gap-3"
        onSubmit={async (e) => {
          e.preventDefault();
          if (!client || !q.trim()) return;
          setBusy(true);
          setErr(null);
          try {
            setRes(await client.knowledgeSearch(q.trim(), 8, col === ALL ? undefined : col, mode));
          } catch (x) {
            setErr(x);
            setRes(null);
            toast.error(describeError(x));
          } finally {
            setBusy(false);
          }
        }}
      >
        <div className="flex gap-2">
          <Input
            aria-label="Запрос"
            value={q}
            onChange={(e) => setQ(e.target.value)}
            placeholder="Запрос"
          />
          <Button size="md" type="submit" loading={busy} disabled={!client || !q.trim()}>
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
      {err ? <ErrorState error={err} compact className="mt-3" /> : null}
      {res && (
        <div className="mt-3 flex flex-col gap-2" data-selectable>
          <p className="text-caption text-muted-foreground">
            {res.hits.length} результатов · режим {res.mode}
            {res.mode !== mode ? ' (запасной: векторы не готовы)' : ''} · {ms(res.total_ms)}
          </p>
          {res.hits.map((h) => (
            <div key={h.chunk_id} className="rounded-lg border border-border p-2">
              <p className="flex items-center gap-2 text-caption text-muted-foreground">
                <span className="font-medium text-foreground">{h.source}</span>
                {h.heading_path && <span className="truncate">› {h.heading_path}</span>}
                <span
                  className="ml-auto tabular-nums"
                  title="Итоговый балл (RRF, BM25 или реранкер)"
                >
                  {sig(h.score)}
                </span>
              </p>
              <p className="line-clamp-3 text-body">{h.text}</p>
            </div>
          ))}
        </div>
      )}
    </SectionPanel>
  );
}
