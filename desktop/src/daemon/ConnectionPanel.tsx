import { useState } from 'react';
import { Play, Plug, RefreshCw, Square, TriangleAlert } from 'lucide-react';

import { useT } from '../shared/lib/i18n';
import { cn } from '../shared/lib/utils';
import { Alert, AlertDescription, AlertTitle } from '../shared/ui/alert';
import { Button } from '../shared/ui/button';
import { CodeBlock } from '../shared/ui/code-block';
import { Input } from '../shared/ui/input';
import { Label } from '../shared/ui/label';
import { pageOrigin } from './address';
import { daemonMessages } from './messages';
import { useConnection } from './store';

/** Origins the webview uses (Tauri custom protocol on Linux/macOS, Windows). */
export const DESKTOP_ORIGINS = ['tauri://localhost', 'http://tauri.localhost'];

/**
 * What to do when there is no connection: start the sidecar (Tauri), retry, change the
 * address (browser), or fix CORS on a daemon started without the Desktop origin.
 */
export function ConnectionPanel({ className }: { className?: string }) {
  const s = useConnection();
  const t = useT(daemonMessages);
  const [url, setUrl] = useState(s.baseUrl);
  const pending = s.phase === 'starting' || s.phase === 'connecting' || s.phase === 'init';
  return (
    <div className={cn('flex flex-col gap-4', className)} data-connection={s.phase}>
      <div className="flex items-start gap-3">
        <span
          className={cn(
            'flex size-10 shrink-0 items-center justify-center rounded-lg',
            pending ? 'bg-primary/10 text-primary' : 'bg-muted text-muted-foreground',
          )}
        >
          <Plug className="size-5" aria-hidden />
        </span>
        <div className="flex min-w-0 flex-1 flex-col gap-1">
          <p className="text-sm font-semibold">
            {s.phase === 'starting'
              ? t('starting')
              : s.phase === 'connecting' || s.phase === 'init'
                ? t('connecting')
                : t('offline')}
          </p>
          <p className="text-sm text-muted-foreground">
            {s.mode === 'web'
              ? t('introWeb', { host: s.baseUrl.replace(/^https?:\/\//, '') })
              : t('intro', { cmd: 'jafari-nano serve' })}{' '}
            {s.error}
          </p>
        </div>
      </div>

      {s.corsBlocked && (
        <Alert variant="warning">
          <TriangleAlert aria-hidden />
          <AlertTitle>{t('corsTitle')}</AlertTitle>
          <AlertDescription>
            <p>{t('corsBody', { file: 'config.toml' })}</p>
            <CodeBlock className="w-full">
              {`[api]\ncors_origins = [${DESKTOP_ORIGINS.map((o) => `"${o}"`).join(', ')}]`}
            </CodeBlock>
          </AlertDescription>
        </Alert>
      )}

      <div className="flex flex-wrap items-center gap-2">
        {s.mode === 'tauri' && (
          <Button onClick={() => void s.start()} loading={s.phase === 'starting'} disabled={s.busy}>
            <Play aria-hidden />
            {t('start')}
          </Button>
        )}
        <Button variant="outline" onClick={() => void s.connect()} disabled={s.busy}>
          <RefreshCw aria-hidden />
          {t('retry')}
        </Button>
        {s.mode === 'tauri' && s.daemon?.owner === 'sidecar' && s.daemon.status === 'running' && (
          <Button variant="destructive" onClick={() => void s.stop()} disabled={s.busy}>
            <Square aria-hidden />
            {t('stop')}
          </Button>
        )}
      </div>

      {s.mode !== 'tauri' && (
        <form
          className="flex flex-col gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            s.setBrowserUrl(url);
          }}
        >
          <Label htmlFor="daemon-url">{t('address')}</Label>
          <div className="flex items-center gap-2">
            <Input
              id="daemon-url"
              value={url}
              onChange={(e) => setUrl(e.target.value)}
              className="min-w-0 flex-1 font-mono"
              spellCheck={false}
            />
            <Button variant="outline" type="submit">
              {t('connect')}
            </Button>
            {s.mode === 'browser' && pageOrigin() && !import.meta.env.DEV && (
              <Button variant="ghost" type="button" onClick={() => s.resetBrowserUrl()}>
                {t('useThisServer')}
              </Button>
            )}
          </div>
        </form>
      )}

      {s.mode === 'tauri' && s.daemon && (
        <div className="flex flex-col gap-1 text-xs text-muted-foreground">
          {s.daemon.binary ? (
            <p data-selectable>{t('binary', { path: s.daemon.binary })}</p>
          ) : (
            <p>{t('binaryMissing', { bin: 'jafari-nano', env: 'JAFARI_NANO_BIN' })}</p>
          )}
          {s.daemon.dataDir && <p data-selectable>{t('dataDir', { path: s.daemon.dataDir })}</p>}
        </div>
      )}

      {s.daemon && s.daemon.log.length > 0 && (
        <details className="text-xs">
          <summary className="cursor-default rounded-lg text-muted-foreground outline-none focus-visible:ring-4 focus-visible:ring-ring/20">
            {t('log', { count: s.daemon.log.length })}
          </summary>
          <CodeBlock className="mt-2 max-h-60">{s.daemon.log.join('\n')}</CodeBlock>
        </details>
      )}
    </div>
  );
}
