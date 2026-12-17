import { useState } from 'react';
import { KeyRound } from 'lucide-react';

import { useT } from '../shared/lib/i18n';
import { Alert, AlertDescription, AlertTitle } from '../shared/ui/alert';
import { Button } from '../shared/ui/button';
import { Input } from '../shared/ui/input';
import { Label } from '../shared/ui/label';
import { daemonMessages } from './messages';
import { useConnection } from './store';

/**
 * The daemon answers `/health` without a key but requires one for `/api/*` and `/v1/*`
 * (`capabilities.auth_required`). Without a key every screen would only show 401s, so the
 * key is asked for above the content — in the Web UI (TD-050) this is the first thing a
 * remote user sees. The full key management stays in the API section.
 */
export function ApiKeyPrompt() {
  const t = useT(daemonMessages);
  const required = useConnection((s) => s.ready?.capabilities.auth_required ?? false);
  const apiKey = useConnection((s) => s.apiKey);
  const setApiKey = useConnection((s) => s.setApiKey);
  const connected = useConnection((s) => s.phase === 'connected');
  const [key, setKey] = useState('');
  if (!connected || !required || apiKey) return null;
  return (
    <Alert variant="warning" data-api-key-prompt="">
      <KeyRound aria-hidden />
      <AlertTitle>{t('keyTitle')}</AlertTitle>
      <AlertDescription>
        <p>{t('keyBody')}</p>
        <form
          className="flex w-full max-w-xl items-end gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            if (key.trim()) setApiKey(key);
          }}
        >
          <div className="flex min-w-0 flex-1 flex-col gap-2">
            <Label htmlFor="api-key-prompt">{t('keyLabel')}</Label>
            <Input
              id="api-key-prompt"
              type="password"
              autoComplete="off"
              spellCheck={false}
              className="font-mono"
              value={key}
              onChange={(e) => setKey(e.target.value)}
            />
          </div>
          <Button type="submit" variant="outline" disabled={!key.trim()}>
            {t('keyApply')}
          </Button>
        </form>
      </AlertDescription>
    </Alert>
  );
}
