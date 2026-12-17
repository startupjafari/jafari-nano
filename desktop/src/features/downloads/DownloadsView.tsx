import { useState } from 'react';
import {
  CircleCheck,
  CircleX,
  Download,
  Layers,
  Pause,
  Play,
  RefreshCw,
  Search,
  Trash2,
  X,
} from 'lucide-react';
import { toast } from 'sonner';

import { downloadFraction, isFinalDownload } from '../../api/downloads';
import type { DownloadFileRecord, DownloadSettings, DownloadView } from '../../api/platform';
import { useDescribeReason } from '../../api/reasons/describe';
import { useUi } from '../../app/ui-store';
import { Page } from '../../components/Page';
import { ServerPath } from '../../components/ServerPath';
import { useApiErrorToast } from '../../components/errors';
import { ErrorState } from '../../components/states';
import { useConnection } from '../../daemon/store';
import { useDownloads } from '../../hooks/useDownloads';
import { bytes, duration, rate } from '../../lib/format';
import { useT, type Translate } from '../../shared/lib/i18n';
import { cn } from '../../shared/lib/utils';
import { Badge } from '../../shared/ui/badge';
import { Button } from '../../shared/ui/button';
import { Card } from '../../shared/ui/card';
import { useConfirm } from '../../shared/ui/confirm-dialog';
import { EmptyState } from '../../shared/ui/empty-state';
import { FieldError } from '../../shared/ui/field-error';
import { Input } from '../../shared/ui/input';
import { Label } from '../../shared/ui/label';
import { Progress } from '../../shared/ui/progress';
import { SectionPanel } from '../../shared/ui/section-panel';
import { Skeleton } from '../../shared/ui/skeleton';
import { Tooltip, TooltipContent, TooltipTrigger } from '../../shared/ui/tooltip';
import { downloadsMessages } from './messages';

type T = Translate<typeof downloadsMessages.ru>;

const STATE_TONE = {
  queued: 'secondary',
  running: 'default',
  paused: 'warning',
  verifying: 'info',
  completed: 'success',
  failed: 'destructive',
  cancelled: 'secondary',
} as const;

const FILE_TONE = {
  pending: 'secondary',
  downloading: 'default',
  verifying: 'info',
  completed: 'success',
  failed: 'destructive',
} as const;

/**
 * Загрузки (ТЗ-3 §21): очередь Download Manager'а демона вживую — снимок `GET /downloads` и
 * поток событий SSE (`hooks/useDownloads`). Пауза/продолжение/отмена и ограничения — только
 * администратору; отказ другим ключам приходит тостом, данные не прячутся.
 */
export function DownloadsView() {
  const t = useT(downloadsMessages);
  const feed = useDownloads();
  const go = useUi((s) => s.go);

  return (
    <Page
      id="downloads"
      actions={
        <>
          <Tooltip>
            <TooltipTrigger asChild>
              <Badge variant={feed.live ? 'success' : 'warning'} data-live={feed.live || undefined}>
                {feed.live ? t('live') : t('reconnecting')}
              </Badge>
            </TooltipTrigger>
            <TooltipContent>{feed.live ? t('liveHint') : t('reconnectingHint')}</TooltipContent>
          </Tooltip>
          <Button size="md" variant="outline" onClick={feed.refetch}>
            <RefreshCw aria-hidden />
            {t('refresh')}
          </Button>
        </>
      }
    >
      <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_24rem]">
        <SectionPanel
          title={t('queueTitle')}
          subtitle={t('queueSubtitle')}
          bodyClassName="flex min-h-48 flex-col gap-2"
        >
          {feed.error && feed.downloads === undefined ? (
            <ErrorState error={feed.error} onRetry={feed.refetch} />
          ) : feed.downloads === undefined ? (
            <div role="status" aria-label={t('loading')} className="flex flex-col gap-2">
              {[0, 1, 2].map((i) => (
                <Skeleton key={i} className="h-28 w-full rounded-xl" />
              ))}
            </div>
          ) : feed.downloads.length === 0 ? (
            <EmptyState
              icon={<Download className="size-6" aria-hidden />}
              title={t('emptyTitle')}
              description={t('emptyDesc')}
              action={
                <Button variant="outline" onClick={() => go('hub')}>
                  <Search aria-hidden />
                  {t('openHub')}
                </Button>
              }
            />
          ) : (
            <>
              {feed.error ? <ErrorState error={feed.error} onRetry={feed.refetch} compact /> : null}
              <ul className="flex flex-col gap-2" aria-label={t('queueTitle')}>
                {feed.downloads.map((d) => (
                  <li key={d.id}>
                    <DownloadCard d={d} onChanged={feed.upsert} onRemoved={feed.refetch} t={t} />
                  </li>
                ))}
              </ul>
            </>
          )}
        </SectionPanel>
        <LimitsPanel settings={feed.settings} onApplied={feed.refetch} />
      </div>
    </Page>
  );
}

function DownloadCard({
  d,
  onChanged,
  onRemoved,
  t,
}: {
  d: DownloadView;
  onChanged: (d: DownloadView) => void;
  onRemoved: () => void;
  t: T;
}) {
  const client = useConnection((s) => s.client);
  const confirm = useConfirm();
  const go = useUi((s) => s.go);
  const describe = useDescribeReason();
  const { show } = useApiErrorToast(`download-${d.id}`);
  const [busy, setBusy] = useState<null | 'pause' | 'resume' | 'remove'>(null);
  const final = isFinalDownload(d.state);
  const fraction = downloadFraction(d);
  const pct = fraction === null ? null : Math.round(fraction * 100);
  const canPause = d.state === 'queued' || d.state === 'running';
  const canResume = d.state === 'paused' || d.state === 'failed';

  async function act(kind: 'pause' | 'resume') {
    if (!client) return;
    setBusy(kind);
    try {
      onChanged(
        kind === 'pause' ? await client.pauseDownload(d.id) : await client.resumeDownload(d.id),
      );
      toast.success(kind === 'pause' ? t('paused') : t('resumed'));
    } catch (e) {
      show(e);
    } finally {
      setBusy(null);
    }
  }

  async function remove() {
    if (!client) return;
    const ok = await confirm({
      title: final ? t('forgetTitle', { name: d.name }) : t('cancelTitle', { name: d.name }),
      description: final ? t('forgetDesc') : t('cancelDesc'),
      confirmLabel: final ? t('forget') : t('cancel'),
      destructive: !final,
    });
    if (!ok) return;
    setBusy('remove');
    try {
      await client.removeDownload(d.id);
      toast.success(t('removed'));
      onRemoved();
    } catch (e) {
      show(e);
    } finally {
      setBusy(null);
    }
  }

  const Icon = d.state === 'completed' ? CircleCheck : d.state === 'failed' ? CircleX : Download;
  return (
    <Card className="gap-3 p-4" data-download={d.state}>
      <div className="flex items-center gap-3">
        <span
          className={cn(
            'flex size-10 shrink-0 items-center justify-center rounded-lg',
            d.state === 'completed'
              ? 'bg-success/10 text-success'
              : d.state === 'failed'
                ? 'bg-destructive/10 text-destructive'
                : 'bg-primary/10 text-primary',
          )}
        >
          <Icon className="size-5" aria-hidden />
        </span>
        <div className="flex min-w-0 flex-1 flex-col gap-1">
          <span className="truncate font-medium" title={d.name}>
            {d.name}
          </span>
          <ServerPath path={d.dest_dir} />
        </div>
        <Badge variant={STATE_TONE[d.state]}>{t(`state.${d.state}`)}</Badge>
        <div className="flex shrink-0 items-center gap-1">
          {canPause && (
            <Button
              size="sm"
              variant="ghost"
              loading={busy === 'pause'}
              onClick={() => void act('pause')}
            >
              <Pause aria-hidden />
              {t('pause')}
            </Button>
          )}
          {canResume && (
            <Button
              size="sm"
              variant="ghost"
              loading={busy === 'resume'}
              onClick={() => void act('resume')}
            >
              <Play aria-hidden />
              {t('resume')}
            </Button>
          )}
          <Button
            size="sm"
            variant="ghost"
            loading={busy === 'remove'}
            onClick={() => void remove()}
          >
            {final ? <Trash2 aria-hidden /> : <X aria-hidden />}
            {final ? t('forget') : t('cancel')}
          </Button>
        </div>
      </div>

      {!final &&
        (pct === null ? (
          <Skeleton
            role="progressbar"
            className="h-2 w-full rounded-full"
            aria-label={t('progressAria', { name: d.name })}
          />
        ) : (
          <Progress value={pct} aria-label={t('progressAria', { name: d.name })} />
        ))}
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground tabular-nums">
        <span data-progress="">
          {d.total_bytes
            ? `${t('progress', { done: bytes(d.bytes_done), total: bytes(d.total_bytes) })}${pct === null ? '' : ` · ${pct} %`}`
            : t('progressUnknown', { done: bytes(d.bytes_done) })}
        </span>
        {d.speed_bps !== null && !final && (
          <span data-speed="">{t('speed', { value: rate(d.speed_bps) })}</span>
        )}
        {d.eta_secs !== null && !final && (
          <span data-eta="">{t('eta', { value: duration(d.eta_secs) })}</span>
        )}
        {d.model_id && (
          <code className="font-mono" data-selectable>
            {d.model_id}
          </code>
        )}
      </div>

      {d.error && (
        <p className="text-xs break-words text-destructive" data-reason={d.error_code}>
          {describe({ code: d.error_code, message: d.error, params: d.error_params })}
        </p>
      )}

      {d.registration?.status === 'registered' && (
        <div className="flex flex-wrap items-center gap-2 text-sm">
          <Badge variant="success">{t('registered', { id: d.registration.model_id })}</Badge>
          <Button size="sm" variant="outline" onClick={() => go('models')}>
            <Layers aria-hidden />
            {t('openModels')}
          </Button>
        </div>
      )}
      {d.registration?.status === 'failed' && (
        <p className="text-xs break-words text-destructive">
          {t('registrationFailed', { error: d.registration.error })}
        </p>
      )}

      {d.files.length > 0 && (
        <details className="text-xs">
          <summary className="cursor-default rounded-lg text-muted-foreground outline-none focus-visible:ring-4 focus-visible:ring-ring/20">
            {t('files', { count: d.files.length })}
          </summary>
          <ul className="mt-2 flex flex-col gap-1">
            {d.files.map((f) => (
              <FileRow key={f.index} f={f} t={t} />
            ))}
          </ul>
        </details>
      )}
    </Card>
  );
}

function FileRow({ f, t }: { f: DownloadFileRecord; t: T }) {
  const describe = useDescribeReason();
  const total = f.total_size ?? f.expected_size;
  return (
    <li className="flex flex-col gap-1 rounded-lg bg-muted/40 px-3 py-2">
      <div className="flex min-w-0 items-center gap-2">
        <code className="min-w-0 flex-1 truncate font-mono" title={f.rel_path} data-selectable>
          {f.rel_path}
        </code>
        {f.reused && <Badge variant="secondary">{t('reused')}</Badge>}
        <Badge variant={FILE_TONE[f.state]}>{t(`file.${f.state}`)}</Badge>
        <span className="shrink-0 text-muted-foreground tabular-nums">
          {total ? `${bytes(f.bytes_done)} / ${bytes(total)}` : bytes(f.bytes_done)}
        </span>
      </div>
      {f.sha256 && (
        <code className="truncate font-mono text-muted-foreground" title={f.sha256} data-selectable>
          sha256 {f.sha256}
        </code>
      )}
      {f.error && (
        <span className="break-words text-destructive" data-reason={f.error_code}>
          {describe({ code: f.error_code, message: f.error, params: f.error_params })}
        </span>
      )}
    </li>
  );
}

/** Integer in 1..=256 (the bounds the daemon checks), or `null`. */
function parseCount(v: string): number | null {
  const n = Number(v.trim());
  return Number.isInteger(n) && n >= 1 && n <= 256 ? n : null;
}

/**
 * The POST body for the limits form. The API is asymmetric: in the response `null` is
 * "unlimited", in the request `0` is "unlimited" and `null` is "unchanged" — an empty field
 * here means unlimited, so it is sent as `0`.
 */
export function limitsBody(concurrent: string, perDownload: string, rateKib: string) {
  const r = rateKib.trim() === '' ? 0 : Number(rateKib.trim());
  return {
    max_concurrent_files: parseCount(concurrent),
    max_files_per_download: parseCount(perDownload),
    rate_limit_bps: Number.isFinite(r) && r >= 0 ? Math.round(r * 1024) : null,
  };
}

function LimitsPanel({
  settings,
  onApplied,
}: {
  settings: DownloadSettings | undefined;
  onApplied: () => void;
}) {
  const t = useT(downloadsMessages);
  return (
    <SectionPanel title={t('settingsTitle')} subtitle={t('settingsSubtitle')}>
      {settings === undefined ? (
        <div role="status" aria-label={t('loading')} className="flex flex-col gap-4">
          {[0, 1, 2].map((i) => (
            <Skeleton key={i} className="h-16 w-full" />
          ))}
        </div>
      ) : (
        // Keyed by the daemon's values: a fresh snapshot (after an apply) refills the form.
        <LimitsForm
          key={`${settings.max_concurrent_files}/${settings.max_files_per_download}/${settings.rate_limit_bps}`}
          settings={settings}
          onApplied={onApplied}
        />
      )}
    </SectionPanel>
  );
}

function LimitsForm({
  settings,
  onApplied,
}: {
  settings: DownloadSettings;
  onApplied: () => void;
}) {
  const t = useT(downloadsMessages);
  const client = useConnection((s) => s.client);
  const { show } = useApiErrorToast('download-settings');
  const [concurrent, setConcurrent] = useState(String(settings.max_concurrent_files));
  const [perDownload, setPerDownload] = useState(String(settings.max_files_per_download));
  const [rateKib, setRateKib] = useState(
    settings.rate_limit_bps ? String(Math.round(settings.rate_limit_bps / 1024)) : '',
  );
  const [saving, setSaving] = useState(false);
  const [touched, setTouched] = useState(false);

  const body = limitsBody(concurrent, perDownload, rateKib);
  const invalid =
    body.max_concurrent_files === null ||
    body.max_files_per_download === null ||
    body.rate_limit_bps === null;

  async function apply(e: React.FormEvent) {
    e.preventDefault();
    setTouched(true);
    if (!client || invalid) return;
    setSaving(true);
    try {
      await client.setDownloadSettings(body);
      toast.success(t('applied'));
      onApplied();
    } catch (err) {
      show(err);
    } finally {
      setSaving(false);
    }
  }

  const current = settings.rate_limit_bps ? rate(settings.rate_limit_bps) : t('unlimited');
  return (
    <form className="flex flex-col gap-4" onSubmit={(e) => void apply(e)} noValidate>
      <div className="flex flex-col gap-2">
        <Label htmlFor="dl-concurrent">{t('concurrent')}</Label>
        <Input
          id="dl-concurrent"
          inputMode="numeric"
          value={concurrent}
          onChange={(e) => setConcurrent(e.target.value)}
          aria-invalid={touched && body.max_concurrent_files === null ? true : undefined}
        />
        <FieldError>
          {touched && body.max_concurrent_files === null ? t('rangeError') : null}
        </FieldError>
      </div>
      <div className="flex flex-col gap-2">
        <Label htmlFor="dl-per">{t('perDownload')}</Label>
        <Input
          id="dl-per"
          inputMode="numeric"
          value={perDownload}
          onChange={(e) => setPerDownload(e.target.value)}
          aria-invalid={touched && body.max_files_per_download === null ? true : undefined}
        />
        <FieldError>
          {touched && body.max_files_per_download === null ? t('rangeError') : null}
        </FieldError>
      </div>
      <div className="flex flex-col gap-2">
        <Label htmlFor="dl-rate">{t('rateLimit')}</Label>
        <Input
          id="dl-rate"
          inputMode="decimal"
          value={rateKib}
          placeholder="0"
          onChange={(e) => setRateKib(e.target.value)}
          aria-invalid={touched && body.rate_limit_bps === null ? true : undefined}
        />
        <FieldError>{touched && body.rate_limit_bps === null ? t('rateError') : null}</FieldError>
        <p className="text-xs text-muted-foreground">{t('rateLimitHint', { current })}</p>
      </div>
      <p className="text-xs text-muted-foreground">{t('adminNote')}</p>
      <div className="flex items-center justify-end gap-2">
        <Button type="submit" loading={saving}>
          {t('apply')}
        </Button>
      </div>
    </form>
  );
}
