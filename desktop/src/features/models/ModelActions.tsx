import { useState } from 'react';
import { toast } from 'sonner';

import type { Job, ModelStatus } from '../../api/types';
import { ServerPathField } from '../../components/ServerPath';
import { useApiErrorToast } from '../../components/errors';
import { useConnection } from '../../daemon/store';
import { useT } from '../../shared/lib/i18n';
import { Button } from '../../shared/ui/button';
import { FieldError } from '../../shared/ui/field-error';
import { Input } from '../../shared/ui/input';
import { Label } from '../../shared/ui/label';
import { Modal } from '../../shared/ui/modal';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '../../shared/ui/select';
import { isAbsoluteServerPath, isPlainId, modelFormat } from './library';
import { modelsMessages } from './messages';

export type ModelAction = 'rename' | 'clone' | 'move' | 'export';

/**
 * Library operations of one model (ТЗ-3 «Мои модели»): rename is synchronous; clone, move
 * and export are daemon jobs (`model_clone|move|export`) handed back to the screen's job
 * runner. All of them are admin-only on the daemon — a refusal comes back as a toast.
 * Destinations are directories on the SERVER (allowed dirs), never on this computer.
 */
export function ModelActionDialog({
  kind,
  model,
  busy,
  onClose,
  onRenamed,
  onStart,
}: {
  kind: ModelAction;
  model: ModelStatus;
  /** Another job of the screen is running: a new one waits. */
  busy: boolean;
  onClose: () => void;
  onRenamed: () => void;
  onStart: (start: () => Promise<Job>) => void;
}) {
  const t = useT(modelsMessages);
  const client = useConnection((s) => s.client);
  const { show } = useApiErrorToast(`model-${kind}`);
  const sp = model.record.spec;
  const jng = modelFormat(sp) === 'jng';
  const [name, setName] = useState(kind === 'rename' ? sp.display_name : '');
  const [newId, setNewId] = useState(kind === 'clone' ? `${sp.id}-copy` : '');
  const [dest, setDest] = useState('');
  const [format, setFormat] = useState<'original' | 'safetensors'>('original');
  const [submitted, setSubmitted] = useState(false);
  const [saving, setSaving] = useState(false);

  const errors = {
    name:
      kind === 'rename' && !name.trim()
        ? t('rename.required')
        : name.trim().length > 200
          ? t('rename.tooLong')
          : null,
    newId: kind === 'clone' && !isPlainId(newId) ? t('clone.idInvalid') : null,
    dest:
      kind === 'move' || kind === 'export'
        ? !dest.trim()
          ? t('dest.required')
          : !isAbsoluteServerPath(dest)
            ? t('dest.absolute')
            : null
        : null,
  };
  const invalid = Object.values(errors).some(Boolean);
  const show_ = (e: string | null) => (submitted ? e : null);

  async function submit() {
    setSubmitted(true);
    if (invalid || !client) return;
    if (kind === 'rename') {
      setSaving(true);
      try {
        await client.renameModel(sp.id, name.trim());
        toast.success(t('rename.done'));
        onRenamed();
      } catch (e) {
        show(e);
      } finally {
        setSaving(false);
      }
      return;
    }
    if (busy) return;
    const destination = dest.trim();
    onStart(() =>
      kind === 'clone'
        ? client.cloneModel(sp.id, { new_id: newId.trim(), display_name: name.trim() || null })
        : kind === 'move'
          ? client.moveModel(sp.id, { destination })
          : client.exportModel(sp.id, { destination, format: jng ? format : 'original' }),
    );
  }

  return (
    <Modal size="lg" title={t(`${kind}.title`, { id: sp.id })} onClose={onClose}>
      <form
        className="flex flex-col gap-4"
        noValidate
        onSubmit={(e) => {
          e.preventDefault();
          void submit();
        }}
      >
        <p className="text-sm text-muted-foreground">{t(`${kind}.intro`)}</p>
        {kind === 'clone' && (
          <div className="flex flex-col gap-2">
            <Label htmlFor="ma-new-id">{t('clone.newId')}</Label>
            <Input
              id="ma-new-id"
              value={newId}
              onChange={(e) => setNewId(e.target.value)}
              spellCheck={false}
              className="font-mono"
              aria-invalid={show_(errors.newId) ? true : undefined}
            />
            <FieldError>{show_(errors.newId)}</FieldError>
          </div>
        )}
        {(kind === 'rename' || kind === 'clone') && (
          <div className="flex flex-col gap-2">
            <Label htmlFor="ma-name">{t('rename.name')}</Label>
            <Input
              id="ma-name"
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder={kind === 'clone' ? t('optional') : undefined}
              aria-invalid={show_(errors.name) ? true : undefined}
            />
            <FieldError>{show_(errors.name)}</FieldError>
          </div>
        )}
        {(kind === 'move' || kind === 'export') && (
          <ServerPathField
            id="ma-dest"
            label={t('dest.label')}
            value={dest}
            onChange={setDest}
            placeholder="/srv/nano/models"
            error={show_(errors.dest)}
            hint={kind === 'export' ? t('export.destHint', { id: sp.id }) : t('move.destHint')}
          />
        )}
        {kind === 'export' && jng && (
          <div className="flex flex-col gap-2">
            <Label htmlFor="ma-format">{t('export.format')}</Label>
            <Select value={format} onValueChange={(v) => setFormat(v as typeof format)}>
              <SelectTrigger id="ma-format">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="original">{t('export.format.original')}</SelectItem>
                <SelectItem value="safetensors">{t('export.format.safetensors')}</SelectItem>
              </SelectContent>
            </Select>
          </div>
        )}
        {kind !== 'rename' && busy && (
          <p className="text-xs text-muted-foreground">{t('import.busy')}</p>
        )}
        <div className="flex items-center justify-between gap-2">
          <Button type="button" variant="outline" onClick={onClose}>
            {t('cancel')}
          </Button>
          <Button type="submit" loading={saving} disabled={kind !== 'rename' && busy}>
            {t(`${kind}.submit`)}
          </Button>
        </div>
      </form>
    </Modal>
  );
}
