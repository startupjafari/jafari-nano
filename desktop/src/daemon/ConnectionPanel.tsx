import { useState } from 'react';
import { Play, Plug, RefreshCw, Square } from 'lucide-react';

import { cn } from '../shared/lib/utils';
import { Button } from '../shared/ui/button';
import { Input } from '../shared/ui/input';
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
  return (
    <div className={cn('flex flex-col gap-3', className)} data-connection={s.phase}>
      <div className="flex items-start gap-3">
        <span className="grid size-10 shrink-0 place-items-center rounded-full bg-muted text-muted-foreground">
          <Plug className="size-5" aria-hidden />
        </span>
        <div className="min-w-0 flex-1">
          <p className="text-heading">
            {s.phase === 'starting'
              ? 'Запуск демона…'
              : s.phase === 'connecting' || s.phase === 'init'
                ? 'Подключение…'
                : 'Нет связи с демоном'}
          </p>
          <p className="text-body text-muted-foreground">
            Desktop — клиент HTTP API <code className="font-mono text-mono">jafari-nano serve</code>
            : модели загружает только демон. {s.error}
          </p>
        </div>
      </div>

      {s.corsBlocked && (
        <div className="rounded-lg border border-warning/40 bg-warning/10 p-3 text-body">
          <p>
            Демон запущен не из Desktop и не разрешает его origin. Добавьте в{' '}
            <code className="font-mono text-mono">config.toml</code> и перезапустите демон:
          </p>
          <pre
            className="mt-2 overflow-x-auto rounded-md bg-muted p-2 font-mono text-mono"
            data-selectable
          >
            {`[api]\ncors_origins = [${DESKTOP_ORIGINS.map((o) => `"${o}"`).join(', ')}]`}
          </pre>
        </div>
      )}

      <div className="flex flex-wrap items-center gap-2">
        {s.mode === 'tauri' && (
          <Button
            size="md"
            onClick={() => void s.start()}
            loading={s.phase === 'starting'}
            disabled={s.busy}
          >
            <Play aria-hidden />
            Запустить демон
          </Button>
        )}
        <Button size="md" variant="outline" onClick={() => void s.connect()} disabled={s.busy}>
          <RefreshCw aria-hidden />
          Повторить
        </Button>
        {s.mode === 'tauri' && s.daemon?.owner === 'sidecar' && s.daemon.status === 'running' && (
          <Button size="md" variant="destructive" onClick={() => void s.stop()} disabled={s.busy}>
            <Square aria-hidden />
            Остановить
          </Button>
        )}
      </div>

      {s.mode === 'browser' && (
        <form
          className="flex flex-wrap items-center gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            s.setBrowserUrl(url);
          }}
        >
          <label htmlFor="daemon-url" className="text-label">
            Адрес демона
          </label>
          <Input
            id="daemon-url"
            value={url}
            onChange={(e) => setUrl(e.target.value)}
            className="w-72"
            spellCheck={false}
          />
          <Button size="md" variant="outline" type="submit">
            Подключиться
          </Button>
        </form>
      )}

      {s.mode === 'tauri' && s.daemon && (
        <div className="text-caption text-muted-foreground">
          {s.daemon.binary ? (
            <p>
              Бинарник:{' '}
              <code className="font-mono" data-selectable>
                {s.daemon.binary}
              </code>
            </p>
          ) : (
            <p>
              Бинарник <code className="font-mono">jafari-nano</code> не найден рядом с Desktop и в
              PATH (переменная <code className="font-mono">JAFARI_NANO_BIN</code> задаёт путь явно).
            </p>
          )}
          {s.daemon.dataDir && (
            <p>
              Каталог данных:{' '}
              <code className="font-mono" data-selectable>
                {s.daemon.dataDir}
              </code>
            </p>
          )}
        </div>
      )}

      {s.daemon && s.daemon.log.length > 0 && (
        <details className="text-caption">
          <summary className="text-muted-foreground">
            Вывод демона ({s.daemon.log.length} строк)
          </summary>
          <pre
            className="mt-2 max-h-60 overflow-auto rounded-md bg-muted p-2 font-mono text-mono"
            data-selectable
          >
            {s.daemon.log.join('\n')}
          </pre>
        </details>
      )}
    </div>
  );
}
