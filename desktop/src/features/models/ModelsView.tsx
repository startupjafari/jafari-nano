import { useState } from 'react';
import { Download, FolderInput, Info, Layers, Power, PowerOff, Trash2 } from 'lucide-react';
import { toast } from 'sonner';

import { describeError } from '../../api/errors';
import type { AddModelRequest, ModelStatus, NeuralTier } from '../../api/types';
import { JobCard, useJobRunner } from '../../components/JobCard';
import { Page, PageGrid, SPAN } from '../../components/Page';
import { Table } from '../../components/data';
import { ErrorState, QueryView } from '../../components/states';
import { useConnection } from '../../daemon/store';
import { useApi } from '../../hooks/useApi';
import { bytes, modelStateLabel, num } from '../../lib/format';
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from '../../shared/ui/alert-dialog';
import { Badge } from '../../shared/ui/badge';
import { Button } from '../../shared/ui/button';
import { Checkbox } from '../../shared/ui/checkbox';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '../../shared/ui/dialog';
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
import { ModelDetailDialog } from './ModelDetailDialog';

function stateVariant(state: string) {
  switch (state) {
    case 'loaded':
    case 'busy':
      return 'success' as const;
    case 'error':
      return 'destructive' as const;
    case 'loading':
    case 'unloading':
    case 'verifying':
    case 'downloading':
      return 'warning' as const;
    default:
      return 'secondary' as const;
  }
}

export function ModelsView() {
  const client = useConnection((s) => s.client);
  const models = useApi((c, signal) => c.models({ signal }), [], { intervalMs: 10_000 });
  const system = useApi((c, signal) => c.system({ signal }), []);
  const runner = useJobRunner((job) => {
    if (job.state === 'succeeded')
      toast.success(job.kind === 'model_add' ? 'Модель добавлена' : 'Модель загружена');
    models.refetch();
  });
  const [adding, setAdding] = useState(false);
  const [detail, setDetail] = useState<string | null>(null);
  const [removing, setRemoving] = useState<ModelStatus | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);

  async function unload(id: string) {
    if (!client) return;
    setBusyId(id);
    try {
      await client.unloadModel(id);
      toast.success(`Модель ${id} выгружена`);
      models.refetch();
    } catch (e) {
      toast.error(describeError(e));
    } finally {
      setBusyId(null);
    }
  }

  return (
    <Page
      id="models"
      actions={
        <Button size="md" onClick={() => setAdding(true)} disabled={!client}>
          <FolderInput aria-hidden />
          Импорт GGUF
        </Button>
      }
    >
      <PageGrid>
        {(runner.job !== null || runner.error !== null) && (
          <div className={SPAN.full}>
            {runner.job && <JobCard job={runner.job} onCancel={() => void runner.cancel()} />}
            {runner.error ? <ErrorState error={runner.error} compact className="mt-2" /> : null}
          </div>
        )}
        <SectionPanel
          className={SPAN.full}
          title="Реестр моделей"
          subtitle="Модели, известные демону. Загружает в память только демон; Desktop лишь просит его об этом."
          bodyClassName="px-2 py-1"
        >
          <QueryView
            state={models}
            isEmpty={(d) => d.length === 0}
            empty={{
              icon: <Layers className="size-5" />,
              title: 'Моделей нет',
              description:
                'Импортируйте GGUF из каталога моделей демона или выполните в терминале: jafari-nano models add <путь>.',
              action: (
                <Button size="md" variant="outline" onClick={() => setAdding(true)}>
                  <FolderInput aria-hidden />
                  Импорт GGUF
                </Button>
              ),
            }}
          >
            {(list) => (
              <Table
                head={['Модель', 'Архитектура', 'Квант.', 'Размер', 'Уровень', 'Состояние', '']}
                rows={list.map((m) => {
                  const sp = m.record.spec;
                  const st = m.state.state;
                  const loaded = st === 'loaded' || st === 'busy';
                  return [
                    <div key="id" className="min-w-0">
                      <p className="truncate font-medium" data-selectable>
                        {sp.id}
                      </p>
                      {sp.display_name && sp.display_name !== sp.id && (
                        <p className="truncate text-caption text-muted-foreground">
                          {sp.display_name}
                        </p>
                      )}
                    </div>,
                    sp.architecture ?? '—',
                    sp.quantization ?? '—',
                    <span key="size" className="tabular-nums">
                      {bytes(sp.size_bytes)}
                      {sp.parameters ? (
                        <span className="text-caption text-muted-foreground">
                          {' '}
                          · {num(sp.parameters / 1e9, 1)}B
                        </span>
                      ) : null}
                    </span>,
                    sp.tier ?? '—',
                    <Badge
                      key="st"
                      variant={stateVariant(st)}
                      title={typeof m.state.detail === 'string' ? m.state.detail : undefined}
                    >
                      {modelStateLabel(st)}
                    </Badge>,
                    <div key="act" className="flex justify-end gap-1">
                      <Button
                        size="sm"
                        variant="ghost"
                        icon
                        aria-label={`Подробнее о ${sp.id}`}
                        onClick={() => setDetail(sp.id)}
                      >
                        <Info aria-hidden />
                      </Button>
                      {loaded ? (
                        <Button
                          size="sm"
                          variant="ghost"
                          loading={busyId === sp.id}
                          onClick={() => void unload(sp.id)}
                        >
                          <PowerOff aria-hidden />
                          Выгрузить
                        </Button>
                      ) : (
                        <Button
                          size="sm"
                          variant="ghost"
                          disabled={runner.active}
                          onClick={() => client && void runner.run(() => client.loadModel(sp.id))}
                        >
                          <Power aria-hidden />
                          Загрузить
                        </Button>
                      )}
                      <Button
                        size="sm"
                        variant="ghost"
                        icon
                        aria-label={`Удалить ${sp.id}`}
                        onClick={() => setRemoving(m)}
                      >
                        <Trash2 aria-hidden />
                      </Button>
                    </div>,
                  ];
                })}
              />
            )}
          </QueryView>
        </SectionPanel>

        <AddModelDialog
          open={adding}
          onOpenChange={setAdding}
          dataDir={system.data?.data_dir ?? null}
          disabled={runner.active}
          onSubmit={(req) => {
            setAdding(false);
            if (client) void runner.run(() => client.addModel(req));
          }}
        />
        <ModelDetailDialog id={detail} onClose={() => setDetail(null)} />
        <RemoveModelDialog
          model={removing}
          onClose={() => setRemoving(null)}
          onRemoved={() => {
            setRemoving(null);
            models.refetch();
          }}
        />
      </PageGrid>
    </Page>
  );
}

const TIERS: { value: NeuralTier | 'none'; label: string }[] = [
  { value: 'none', label: 'по метаданным' },
  { value: 'small', label: 'small (≤ 0.8B, Fast)' },
  { value: 'standard', label: 'standard (0.8–2B)' },
  { value: 'deep', label: 'deep (крупнейшая, Deep)' },
];

function AddModelDialog({
  open,
  onOpenChange,
  onSubmit,
  dataDir,
  disabled,
}: {
  open: boolean;
  onOpenChange: (o: boolean) => void;
  onSubmit: (req: AddModelRequest) => void;
  dataDir: string | null;
  disabled: boolean;
}) {
  const [path, setPath] = useState('');
  const [id, setId] = useState('');
  const [name, setName] = useState('');
  const [sha, setSha] = useState('');
  const [mode, setMode] = useState<NonNullable<AddModelRequest['mode']>>('in_place');
  const [tier, setTier] = useState<NeuralTier | 'none'>('none');
  const valid = path.trim().toLowerCase().endsWith('.gguf');
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>Импорт локальной GGUF-модели</DialogTitle>
          <DialogDescription>
            Путь на машине демона внутри каталога моделей
            {dataDir ? (
              <>
                {' '}
                (по умолчанию <code className="font-mono text-mono">{dataDir}/models</code>)
              </>
            ) : null}
            . Файлы вне него API не принимает: их импортирует CLI —{' '}
            <code className="font-mono text-mono">jafari-nano models add &lt;путь&gt;</code>.
            Хэширование крупного файла занимает секунды — это задача с прогрессом.
          </DialogDescription>
        </DialogHeader>
        <form
          id="add-model"
          className="grid gap-3"
          onSubmit={(e) => {
            e.preventDefault();
            if (!valid) return;
            onSubmit({
              path: path.trim(),
              id: id.trim() || undefined,
              display_name: name.trim() || undefined,
              sha256: sha.trim() || undefined,
              mode,
              tier: tier === 'none' ? undefined : tier,
            });
          }}
        >
          <div className="grid gap-1">
            <Label htmlFor="m-path">Путь к .gguf</Label>
            <Input
              id="m-path"
              value={path}
              onChange={(e) => setPath(e.target.value)}
              spellCheck={false}
              placeholder="/…/models/qwen.gguf"
            />
          </div>
          <div className="grid grid-cols-2 gap-3">
            <div className="grid gap-1">
              <Label htmlFor="m-id">Идентификатор</Label>
              <Input
                id="m-id"
                value={id}
                onChange={(e) => setId(e.target.value)}
                placeholder="из имени файла"
                spellCheck={false}
              />
            </div>
            <div className="grid gap-1">
              <Label htmlFor="m-name">Название</Label>
              <Input
                id="m-name"
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="необязательно"
              />
            </div>
          </div>
          <div className="grid grid-cols-2 gap-3">
            <div className="grid gap-1">
              <Label htmlFor="m-mode">Способ</Label>
              <Select value={mode} onValueChange={(v) => setMode(v as typeof mode)}>
                <SelectTrigger id="m-mode">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="in_place">на месте</SelectItem>
                  <SelectItem value="copy">копировать</SelectItem>
                  <SelectItem value="hardlink">жёсткая ссылка</SelectItem>
                  <SelectItem value="move">переместить</SelectItem>
                </SelectContent>
              </Select>
            </div>
            <div className="grid gap-1">
              <Label htmlFor="m-tier">Уровень</Label>
              <Select value={tier} onValueChange={(v) => setTier(v as typeof tier)}>
                <SelectTrigger id="m-tier">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {TIERS.map((t) => (
                    <SelectItem key={t.value} value={t.value}>
                      {t.label}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
          </div>
          <div className="grid gap-1">
            <Label htmlFor="m-sha">SHA-256 (проверка)</Label>
            <Input
              id="m-sha"
              value={sha}
              onChange={(e) => setSha(e.target.value)}
              placeholder="необязательно"
              spellCheck={false}
              className="font-mono"
            />
          </div>
        </form>
        <DialogFooter>
          <Button size="md" variant="outline" onClick={() => onOpenChange(false)}>
            Отмена
          </Button>
          <Button size="md" type="submit" form="add-model" disabled={!valid || disabled}>
            <Download aria-hidden />
            Импортировать
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

function RemoveModelDialog({
  model,
  onClose,
  onRemoved,
}: {
  model: ModelStatus | null;
  onClose: () => void;
  onRemoved: () => void;
}) {
  const client = useConnection((s) => s.client);
  const [deleteFile, setDeleteFile] = useState(false);
  const [busy, setBusy] = useState(false);
  const id = model?.record.spec.id ?? '';
  const owned = model ? ['copied', 'hardlinked', 'moved'].includes(model.record.install) : false;
  return (
    <AlertDialog open={model !== null} onOpenChange={(o) => !o && onClose()}>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>Удалить модель {id}?</AlertDialogTitle>
          <AlertDialogDescription>
            Демон выгрузит её (если загружена) и уберёт из реестра.
            {owned
              ? ' Файл весов принадлежит Nano и может быть удалён.'
              : ' Файл весов останется на месте.'}
          </AlertDialogDescription>
        </AlertDialogHeader>
        {owned && (
          <label className="flex items-center gap-2 text-body">
            <Checkbox checked={deleteFile} onCheckedChange={(v) => setDeleteFile(v === true)} />
            Удалить и файл весов
          </label>
        )}
        <AlertDialogFooter>
          <AlertDialogCancel>Отмена</AlertDialogCancel>
          <AlertDialogAction
            disabled={busy}
            onClick={async (e) => {
              e.preventDefault();
              if (!client) return;
              setBusy(true);
              try {
                const r = await client.removeModel(id, deleteFile);
                toast.success(
                  `Модель ${r.removed} удалена${r.was_loaded ? ' (была загружена)' : ''}`,
                );
                onRemoved();
              } catch (err) {
                toast.error(describeError(err));
              } finally {
                setBusy(false);
              }
            }}
          >
            Удалить
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}
