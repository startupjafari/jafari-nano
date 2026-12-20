import { useState } from 'react';
import { Eye, EyeOff } from 'lucide-react';
import { toast } from 'sonner';

import type { ModelStatus } from '../../api/types';
import { useApiErrorToast } from '../../components/errors';
import { useConnection } from '../../daemon/store';
import { bytes } from '../../lib/format';
import { useT, type Translate } from '../../shared/lib/i18n';
import { Badge } from '../../shared/ui/badge';
import { KeyValueList } from '../../shared/ui/key-value-list';
import { Label } from '../../shared/ui/label';
import { ToggleSwitch } from '../../shared/ui/toggle-switch';
import { Tooltip, TooltipContent, TooltipTrigger } from '../../shared/ui/tooltip';
import { modelsMessages } from './messages';

type T = Translate<typeof modelsMessages.ru>;

/** Why images are (not) accepted, one sentence for a tooltip or the panel. */
export function visionHint(t: T, m: ModelStatus): string | null {
  const v = m.vision;
  if (!v) return null;
  const vars = { file: v.projector, size: bytes(v.projector_bytes) };
  if (m.capabilities?.vision) return t('vision.hintOn', vars);
  switch (v.reason) {
    case 'disabled_globally':
      return t('vision.hintGlobal');
    case 'not_loaded_with_projector':
      return t('vision.hintNotLoaded');
    default:
      return t('vision.hintOff', vars);
  }
}

/** «Зрение» badge of a model with a linked vision projector (on/off with the reason). */
export function VisionBadge({ m }: { m: ModelStatus }) {
  const t = useT(modelsMessages);
  if (!m.vision) return null;
  const on = m.capabilities?.vision === true;
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <span
          tabIndex={0}
          className="inline-flex rounded-full outline-none focus-visible:ring-4 focus-visible:ring-ring/20"
        >
          <Badge variant={on ? 'success' : 'outline'} data-vision={on ? 'on' : 'off'}>
            {on ? (
              <Eye className="size-3.5" aria-hidden />
            ) : (
              <EyeOff className="size-3.5" aria-hidden />
            )}
            {on ? t('vision.badge') : t('vision.badgeOff')}
          </Badge>
        </span>
      </TooltipTrigger>
      <TooltipContent className="max-w-xs">{visionHint(t, m)}</TooltipContent>
    </Tooltip>
  );
}

/**
 * Vision section of the model card: projector, size and the on/off switch
 * (`POST /api/v1/models/{id}/vision`, admin). A loaded model whose instance no longer matches
 * is unloaded by the daemon.
 */
export function VisionPanel({ m, onChanged }: { m: ModelStatus; onChanged: () => void }) {
  const t = useT(modelsMessages);
  const client = useConnection((s) => s.client);
  const { show } = useApiErrorToast('model-vision');
  const [saving, setSaving] = useState(false);
  const v = m.vision;
  if (!v) return null;
  const id = m.record.spec.id;

  async function toggle(enabled: boolean) {
    if (!client) return;
    setSaving(true);
    try {
      const r = await client.setModelVision(id, { enabled });
      toast.success(t(enabled ? 'vision.enabled' : 'vision.disabled', { id }), {
        description: r.unloaded ? t('vision.unloaded') : undefined,
      });
      onChanged();
    } catch (e) {
      show(e);
    } finally {
      setSaving(false);
    }
  }

  return (
    <section className="flex flex-col gap-3" aria-label={t('vision.title')} data-vision-panel="">
      <div className="flex items-center gap-2">
        <h3 className="text-sm font-semibold">{t('vision.title')}</h3>
        <VisionBadge m={m} />
      </div>
      <KeyValueList
        className="grid-cols-[11rem_1fr]"
        items={[
          [
            t('vision.projector'),
            <code key="p" className="font-mono text-xs break-all">
              {v.projector}
            </code>,
          ],
          [t('vision.projectorSize'), bytes(v.projector_bytes)],
        ]}
      />
      <div className="flex items-start gap-3">
        <ToggleSwitch
          id="vision-switch"
          checked={v.enabled}
          disabled={saving || !client}
          onChange={(on) => void toggle(on)}
        />
        <div className="flex flex-col gap-1">
          <Label htmlFor="vision-switch">{t('vision.switch')}</Label>
          <p className="text-xs text-muted-foreground">{t('vision.switchHint')}</p>
          {v.reason !== 'disabled' && !m.capabilities?.vision && (
            <p className="text-xs text-muted-foreground">{visionHint(t, m)}</p>
          )}
          {v.reload_required && <p className="text-xs text-warning">{t('vision.reload')}</p>}
        </div>
      </div>
    </section>
  );
}
