import { useState } from 'react';
import { Play, Plug, RefreshCw, Square, TriangleAlert } from 'lucide-react';

import { plural } from '../lib/format';
import { cn } from '../shared/lib/utils';
import { Alert, AlertDescription, AlertTitle } from '../shared/ui/alert';
import { Button } from '../shared/ui/button';
import { CodeBlock } from '../shared/ui/code-block';
import { Input } from '../shared/ui/input';
import { Label } from '../shared/ui/label';
import { useConnection } from './store';

/** Origins the webview uses (Tauri custom protocol on Linux/macOS, Windows). */
export const DESKTOP_ORIGINS = ['tauri://localhost', 'http://tauri.localhost'];

/**
 * What to do when there is no connection: start the sidecar (Tauri), retry, change the
 * address (browser), or fix CORS on a daemon started without the Desktop origin.
 */
export function ConnectionPanel({ className }: { className?: string }) {
  const s = useConnection();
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
              ? 'Запуск демона…'
              : s.phase === 'connecting' || s.phase === 'init'
                ? 'Подключение…'
                : 'Нет связи с демоном'}
          </p>
          <p className="text-sm text-muted-foreground">
            Desktop — клиент HTTP API{' '}
            <code className="font-mono text-xs" data-selectable>
              jafari-nano serve
            </code>
            : модели загружает только демон. {s.error}
          </p>
        </div>
      </div>

      {s.corsBlocked && (
        <Alert variant="warning">
          <TriangleAlert aria-hidden />
          <AlertTitle>Демон не разрешает origin Desktop</AlertTitle>
          <AlertDescription>
            <p>
              Он запущен не из Desktop. Добавьте в{' '}
              <code className="font-mono text-xs" data-selectable>
                config.toml
              </code>{' '}
              и перезапустите демон:
            </p>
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
            Запустить демон
          </Button>
        )}
        <Button variant="outline" onClick={() => void s.connect()} disabled={s.busy}>
          <RefreshCw aria-hidden />
          Повторить
        </Button>
        {s.mode === 'tauri' && s.daemon?.owner === 'sidecar' && s.daemon.status === 'running' && (
          <Button variant="destructive" onClick={() => void s.stop()} disabled={s.busy}>
            <Square aria-hidden />
            Остановить
          </Button>
        )}
      </div>

      {s.mode === 'browser' && (
        <form
          className="flex flex-col gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            s.setBrowserUrl(url);
          }}
        >
          <Label htmlFor="daemon-url">Адрес демона</Label>
          <div className="flex items-center gap-2">
            <Input
              id="daemon-url"
              value={url}
              onChange={(e) => setUrl(e.target.value)}
              className="min-w-0 flex-1 font-mono"
              spellCheck={false}
            />
            <Button variant="outline" type="submit">
              Подключиться
            </Button>
          </div>
        </form>
      )}

      {s.mode === 'tauri' && s.daemon && (
        <div className="flex flex-col gap-1 text-xs text-muted-foreground">
          {s.daemon.binary ? (
            <p>
              Бинарник:{' '}
              <code className="font-mono text-foreground" data-selectable>
                {s.daemon.binary}
              </code>
            </p>
          ) : (
            <p>
              Бинарник{' '}
              <code className="font-mono" data-selectable>
                jafari-nano
              </code>{' '}
              не найден рядом с Desktop и в PATH (переменная{' '}
              <code className="font-mono" data-selectable>
                JAFARI_NANO_BIN
              </code>{' '}
              задаёт путь явно).
            </p>
          )}
          {s.daemon.dataDir && (
            <p>
              Каталог данных:{' '}
              <code className="font-mono text-foreground" data-selectable>
                {s.daemon.dataDir}
              </code>
            </p>
          )}
        </div>
      )}

      {s.daemon && s.daemon.log.length > 0 && (
        <details className="flex flex-col gap-2 text-xs">
          <summary className="cursor-default rounded-lg text-muted-foreground outline-none focus-visible:ring-4 focus-visible:ring-ring/20">
            Вывод демона ({s.daemon.log.length}{' '}
            {plural(s.daemon.log.length, 'строка', 'строки', 'строк')})
          </summary>
          <CodeBlock className="mt-2 max-h-60">{s.daemon.log.join('\n')}</CodeBlock>
        </details>
      )}
    </div>
  );
}
