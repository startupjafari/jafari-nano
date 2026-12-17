import { useEffect, useRef, useState } from 'react';
import { FolderOpen, Info, Link2, Search, SearchX } from 'lucide-react';

import type {
  HubModelSummary,
  HubSearchParams,
  HubSourceName,
  HubSourceWire,
  HubSort,
  StorageFormat,
} from '../../api/platform';
import { Page } from '../../components/Page';
import { ServerPathField } from '../../components/ServerPath';
import { ErrorState, QueryView } from '../../components/states';
import { useConnection } from '../../daemon/store';
import { useApi } from '../../hooks/useApi';
import { isoTime, num } from '../../lib/format';
import { useT, type Translate } from '../../shared/lib/i18n';
import { Alert, AlertDescription } from '../../shared/ui/alert';
import { Badge } from '../../shared/ui/badge';
import { Button } from '../../shared/ui/button';
import { Card } from '../../shared/ui/card';
import { EmptyState } from '../../shared/ui/empty-state';
import { Input } from '../../shared/ui/input';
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
import { ModelCardDialog } from './ModelCardDialog';
import { hubMessages } from './messages';

export type HubT = Translate<typeof hubMessages.ru>;

/** Response objects spell the source with serde (`hugging_face`); inputs use `huggingface`. */
export function sourceName(s: HubSourceWire | HubSourceName | string): HubSourceName | string {
  switch (s) {
    case 'hugging_face':
      return 'huggingface';
    case 'model_scope':
      return 'modelscope';
    case 'git_hub':
      return 'github';
    default:
      return s;
  }
}

export function sourceLabel(t: HubT, s: string): string {
  const key = `source.${sourceName(s)}` as keyof typeof hubMessages.ru;
  return key in hubMessages.ru ? t(key) : s;
}

/** Sources without a search: the model is opened by its URL or server path. */
const OPEN_ONLY = new Set(['url', 'local']);

interface SearchForm {
  q: string;
  author: string;
  task: string;
  format: 'any' | StorageFormat;
  sort: HubSort;
}

const EMPTY_FORM: SearchForm = { q: '', author: '', task: '', format: 'any', sort: 'downloads' };

/**
 * Каталог моделей (ТЗ-3 §21): поиск по источникам хаба через демон (`/api/v1/hub/*`),
 * карточка модели, план и постановка в очередь загрузок. Всё, что видно, — ответ демона;
 * то, чего API не даёт (требования к железу до загрузки), показано как грубая оценка.
 */
export function HubView() {
  const t = useT(hubMessages);
  const sources = useApi((c, signal) => c.hubSources({ signal }), []);
  const [source, setSource] = useState<string>('huggingface');
  const [open, setOpen] = useState<{ source: string; id: string } | null>(null);

  // The chosen source, or the first one the daemon has if that one is not configured.
  const list = sources.data?.sources ?? [];
  const active = list.some((s) => s.source === source) ? source : (list[0]?.source ?? source);
  const current = list.find((s) => s.source === active);

  return (
    <Page id="hub">
      <QueryView
        state={sources}
        skeleton={<Skeleton className="h-36 w-full rounded-xl" />}
        isEmpty={(d) => d.sources.length === 0}
        empty={{ title: t('emptyTitle'), description: sources.data?.note ?? undefined }}
      >
        {(d) => (
          <div className="flex flex-col gap-4">
            {d.note && (
              <Alert variant="info">
                <Info aria-hidden />
                <AlertDescription>{d.note}</AlertDescription>
              </Alert>
            )}
            <Card className="gap-3 p-4">
              <div className="flex flex-wrap items-end gap-3">
                <div className="flex w-56 flex-col gap-2">
                  <Label htmlFor="hub-source">{t('source')}</Label>
                  <Select value={active} onValueChange={setSource}>
                    <SelectTrigger id="hub-source" size="md">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      {d.sources.map((s) => (
                        <SelectItem key={s.source} value={s.source}>
                          {sourceLabel(t, s.source)}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>
                {current && !OPEN_ONLY.has(active) && (
                  <Badge
                    variant={current.token_configured ? 'success' : 'secondary'}
                    className="mb-2"
                  >
                    {current.token_configured ? t('tokenYes') : t('tokenNo')}
                  </Badge>
                )}
              </div>
              {OPEN_ONLY.has(active) ? (
                <OpenById source={active} onOpen={(id) => setOpen({ source: active, id })} t={t} />
              ) : (
                <SearchArea
                  key={active}
                  source={active}
                  t={t}
                  onOpen={(m) => setOpen({ source: sourceName(m.source), id: m.id })}
                  onOpenId={(id) => setOpen({ source: active, id })}
                />
              )}
            </Card>
          </div>
        )}
      </QueryView>
      {open && (
        <ModelCardDialog
          source={open.source}
          id={open.id}
          tokenConfigured={
            sources.data?.sources.find((s) => s.source === open.source)?.token_configured ?? null
          }
          onClose={() => setOpen(null)}
        />
      )}
    </Page>
  );
}

function OpenById({
  source,
  onOpen,
  t,
}: {
  source: string;
  onOpen: (id: string) => void;
  t: HubT;
}) {
  const [id, setId] = useState('');
  const submit = (e: React.FormEvent) => {
    e.preventDefault();
    if (id.trim()) onOpen(id.trim());
  };
  return (
    <form className="flex items-end gap-2" onSubmit={submit}>
      <div className="min-w-0 flex-1">
        {source === 'local' ? (
          <ServerPathField
            id="hub-open-local"
            label={t('openLocalLabel')}
            value={id}
            onChange={setId}
            hint={t('openLocalHint')}
          />
        ) : (
          <div className="flex flex-col gap-2">
            <Label htmlFor="hub-open-url">
              <Link2 className="size-4 text-muted-foreground" aria-hidden />
              {t('openUrlLabel')}
            </Label>
            <Input
              id="hub-open-url"
              className="font-mono"
              spellCheck={false}
              value={id}
              onChange={(e) => setId(e.target.value)}
            />
            <p className="text-xs text-muted-foreground">{t('openUrlHint')}</p>
          </div>
        )}
      </div>
      <Button type="submit" variant="outline" disabled={!id.trim()} className="mb-6">
        <FolderOpen aria-hidden />
        {t('open')}
      </Button>
    </form>
  );
}

interface Results {
  items: HubModelSummary[];
  next: string | null;
}

function SearchArea({
  source,
  t,
  onOpen,
  onOpenId,
}: {
  source: string;
  t: HubT;
  onOpen: (m: HubModelSummary) => void;
  onOpenId: (id: string) => void;
}) {
  const client = useConnection((s) => s.client);
  const [form, setForm] = useState<SearchForm>(EMPTY_FORM);
  const [params, setParams] = useState<HubSearchParams | null>(null);
  const [results, setResults] = useState<Results | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [loading, setLoading] = useState(false);
  const [more, setMore] = useState(false);
  const [openId, setOpenId] = useState('');
  const inflight = useRef<AbortController | null>(null);

  // A source switch remounts this component: drop the request of the old one.
  useEffect(() => () => inflight.current?.abort(), []);

  /** One search request; a newer one (or "load more") supersedes the older. */
  async function run(p: HubSearchParams, cursor?: string) {
    if (!client) return;
    inflight.current?.abort();
    const ctl = new AbortController();
    inflight.current = ctl;
    if (cursor) setMore(true);
    else {
      setLoading(true);
      setResults(null);
    }
    setError(null);
    try {
      const page = await client.hubSearch(cursor ? { ...p, cursor } : p, { signal: ctl.signal });
      if (ctl.signal.aborted) return;
      setResults((r) => ({
        items: cursor ? [...(r?.items ?? []), ...page.items] : page.items,
        next: page.next_cursor,
      }));
    } catch (e) {
      if (!ctl.signal.aborted) setError(e);
    } finally {
      if (inflight.current === ctl) {
        inflight.current = null;
        setLoading(false);
        setMore(false);
      }
    }
  }

  function submit(e: React.FormEvent) {
    e.preventDefault();
    const p: HubSearchParams = {
      source: source as HubSearchParams['source'],
      q: form.q.trim() || undefined,
      author: form.author.trim() || undefined,
      task: form.task.trim() || undefined,
      format: form.format === 'any' ? undefined : form.format,
      sort: form.sort,
      limit: 30,
    };
    setParams(p);
    void run(p);
  }

  const set = <K extends keyof SearchForm>(k: K, v: SearchForm[K]) =>
    setForm((f) => ({ ...f, [k]: v }));

  return (
    <div className="flex flex-col gap-4">
      <form
        className="grid items-end gap-3 md:grid-cols-2 xl:grid-cols-[minmax(0,2fr)_minmax(0,1fr)_minmax(0,1fr)_10rem_11rem_auto]"
        onSubmit={submit}
        role="search"
      >
        <div className="flex flex-col gap-2">
          <Label htmlFor="hub-q">{t('query')}</Label>
          <Input
            id="hub-q"
            size="md"
            value={form.q}
            placeholder={t('queryPlaceholder')}
            onChange={(e) => set('q', e.target.value)}
          />
        </div>
        <div className="flex flex-col gap-2">
          <Label htmlFor="hub-author">{t('author')}</Label>
          <Input
            id="hub-author"
            size="md"
            value={form.author}
            onChange={(e) => set('author', e.target.value)}
          />
        </div>
        <div className="flex flex-col gap-2">
          <Label htmlFor="hub-task">{t('task')}</Label>
          <Input
            id="hub-task"
            size="md"
            className="font-mono"
            value={form.task}
            placeholder={t('taskPlaceholder')}
            onChange={(e) => set('task', e.target.value)}
          />
        </div>
        <div className="flex flex-col gap-2">
          <Label htmlFor="hub-format">{t('format')}</Label>
          <Select
            value={form.format}
            onValueChange={(v) => set('format', v as SearchForm['format'])}
          >
            <SelectTrigger id="hub-format" size="md">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="any">{t('format.any')}</SelectItem>
              <SelectItem value="gguf">GGUF</SelectItem>
              <SelectItem value="safetensors">safetensors</SelectItem>
            </SelectContent>
          </Select>
        </div>
        <div className="flex flex-col gap-2">
          <Label htmlFor="hub-sort">{t('sort')}</Label>
          <Select value={form.sort} onValueChange={(v) => set('sort', v as HubSort)}>
            <SelectTrigger id="hub-sort" size="md">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="downloads">{t('sort.downloads')}</SelectItem>
              <SelectItem value="likes">{t('sort.likes')}</SelectItem>
              <SelectItem value="updated">{t('sort.updated')}</SelectItem>
            </SelectContent>
          </Select>
        </div>
        <Button type="submit" size="md" loading={loading}>
          <Search aria-hidden />
          {t('search')}
        </Button>
      </form>

      <form
        className="flex items-end gap-2"
        onSubmit={(e) => {
          e.preventDefault();
          if (openId.trim()) onOpenId(openId.trim());
        }}
      >
        <div className="flex min-w-0 flex-1 flex-col gap-2">
          <Label htmlFor="hub-open-id">{t('openIdLabel')}</Label>
          <Input
            id="hub-open-id"
            size="md"
            className="font-mono"
            spellCheck={false}
            placeholder={t('openIdPlaceholder')}
            value={openId}
            onChange={(e) => setOpenId(e.target.value)}
          />
        </div>
        <Button type="submit" size="md" variant="outline" disabled={!openId.trim()}>
          <FolderOpen aria-hidden />
          {t('open')}
        </Button>
      </form>

      <SectionPanel
        title={t('resultsTitle')}
        subtitle={t('resultsSubtitle', { source: sourceLabel(t, source) })}
        bodyClassName="flex min-h-48 flex-col gap-3 p-0"
      >
        {error && !results ? (
          <div className="flex flex-1 flex-col p-4">
            <ErrorState error={error} onRetry={params ? () => void run(params) : undefined} />
          </div>
        ) : !params ? (
          <EmptyState
            icon={<Search className="size-6" aria-hidden />}
            title={t('idleTitle')}
            description={t('idleDesc')}
          />
        ) : !results || loading ? (
          <ResultsTable t={t} loading />
        ) : results.items.length === 0 ? (
          <EmptyState
            icon={<SearchX className="size-6" aria-hidden />}
            title={t('emptyTitle')}
            description={t('emptyDesc')}
          />
        ) : (
          <>
            {error ? <ErrorState error={error} compact className="mx-4 mt-3" /> : null}
            <ResultsTable t={t} items={results.items} onOpen={onOpen} />
            {results.next && (
              <div className="flex justify-center px-4 pb-4">
                <Button
                  variant="outline"
                  loading={more}
                  onClick={() => params && results?.next && void run(params, results.next)}
                >
                  {t('loadMore')}
                </Button>
              </div>
            )}
          </>
        )}
      </SectionPanel>
    </div>
  );
}

const COLS = ['auto', '9rem', '9rem', '7rem', '6rem', '9rem', '10rem'] as const;

function ResultsTable({
  t,
  items,
  loading,
  onOpen,
}: {
  t: HubT;
  items?: HubModelSummary[];
  loading?: boolean;
  onOpen?: (m: HubModelSummary) => void;
}) {
  return (
    <Table fixed cols={COLS}>
      <TableHeader>
        <TableRow>
          <TableHead className="truncate">{t('colModel')}</TableHead>
          <TableHead className="truncate">{t('colFormats')}</TableHead>
          <TableHead className="truncate">{t('colTask')}</TableHead>
          <TableHead numeric className="truncate">
            {t('colDownloads')}
          </TableHead>
          <TableHead numeric className="truncate">
            {t('colLikes')}
          </TableHead>
          <TableHead className="truncate">{t('colUpdated')}</TableHead>
          <TableHead className="truncate">{t('colLicense')}</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {loading ? (
          <TableSkeletonRows columns={COLS.length} rows={6} />
        ) : (
          items?.map((m) => (
            <TableRow key={`${m.source}:${m.id}`} data-hub-model={m.id}>
              <TableCell>
                <div className="flex min-w-0 flex-col items-start gap-0.5">
                  <Button
                    variant="link"
                    size="sm"
                    className="h-auto max-w-full justify-start px-0"
                    onClick={() => onOpen?.(m)}
                  >
                    <span className="truncate">{m.name}</span>
                  </Button>
                  <span className="flex max-w-full items-center gap-1">
                    <TableText value={m.id} className="font-mono text-xs text-muted-foreground" />
                    {m.gate && m.gate !== 'open' && <Badge variant="warning">{t('gated')}</Badge>}
                    {m.private && <Badge variant="warning">{t('private')}</Badge>}
                  </span>
                </div>
              </TableCell>
              <TableCell>
                <TableText value={m.formats.join(', ')} />
              </TableCell>
              <TableCell>
                <TableText value={m.task} className="font-mono text-xs" />
              </TableCell>
              <TableCell className="text-right tabular-nums">{num(m.downloads)}</TableCell>
              <TableCell className="text-right tabular-nums">{num(m.likes)}</TableCell>
              <TableCell className="tabular-nums">
                {m.updated ? isoTime(m.updated) : null}
              </TableCell>
              <TableCell>
                <TableText value={m.license} className="font-mono text-xs" />
              </TableCell>
            </TableRow>
          ))
        )}
      </TableBody>
    </Table>
  );
}
