import { useState, type ComponentProps, type ReactNode } from 'react';
import { Download, FolderInput, Info, Layers, Power, PowerOff, Trash2 } from 'lucide-react';
import { toast } from 'sonner';

import type { AddModelRequest, ModelStatus, NeuralTier } from '../../api/types';
import { JobCard, useJobRunner } from '../../components/JobCard';
import { Page } from '../../components/Page';
import { useApiErrorToast } from '../../components/errors';
import { QueryView } from '../../components/states';
import { useJobErrorToast } from '../../components/useJobErrorToast';
import { useConnection } from '../../daemon/store';
import { useApi } from '../../hooks/useApi';
import { bytes, modelStateLabel, num } from '../../lib/format';
import {
  AlertDialog,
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
import { useConfirm } from '../../shared/ui/confirm-dialog';
import { FieldError } from '../../shared/ui/field-error';
import { Input } from '../../shared/ui/input';
import { Label } from '../../shared/ui/label';
import { Modal } from '../../shared/ui/modal';
import { SectionPanel } from '../../shared/ui/section-panel';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '../../shared/ui/select';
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
import { Tooltip, TooltipContent, TooltipTrigger } from '../../shared/ui/tooltip';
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

/** Weight files Nano copied/linked/moved itself: removing the model may delete them too. */
function ownsWeights(m: ModelStatus): boolean {
  return ['copied', 'hardlinked', 'moved'].includes(m.record.install);
}

/** An icon button with its name in a tooltip (DESIGN_RULES §6.1: icon button + Tooltip). */
function IconAction({
  label,
  children,
  ...props
}: { label: string; children: ReactNode } & Omit<
  ComponentProps<typeof Button>,
  'aria-label' | 'icon' | 'size' | 'variant'
>) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Button size="sm" variant="ghost" icon aria-label={label} {...props}>
          {children}
        </Button>
      </TooltipTrigger>
      <TooltipContent>{label}</TooltipContent>
    </Tooltip>
  );
}

/** Registry table frame: the header stays on screen while the rows load (§10.7 p. 7). */
function RegistryTable({ children }: { children: ReactNode }) {
  return (
    <Table fixed cols={['25%', '12%', '10%', '14%', '10%', '13%', '16%']}>
      <TableHeader>
        <TableRow>
          <TableHead className="truncate">Модель</TableHead>
          <TableHead className="truncate">Архитектура</TableHead>
          <TableHead className="truncate">Квант.</TableHead>
          <TableHead numeric className="truncate">
            Размер
          </TableHead>
          <TableHead className="truncate">Уровень</TableHead>
          <TableHead className="truncate">Состояние</TableHead>
          <TableHead>
            <span className="sr-only">Действия</span>
          </TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>{children}</TableBody>
    </Table>
  );
}

export function ModelsView() {
  const client = useConnection((s) => s.client);
  const confirm = useConfirm();
  const { show: showUnloadError } = useApiErrorToast('model-unload');
  const { show: showRemoveError } = useApiErrorToast('model-remove');
  const models = useApi((c, signal) => c.models({ signal }), [], { intervalMs: 10_000 });
  const system = useApi((c, signal) => c.system({ signal }), []);
  const runner = useJobRunner((job) => {
    if (job.state === 'succeeded')
      toast.success(job.kind === 'model_add' ? 'Модель добавлена' : 'Модель загружена');
    models.refetch();
  });
  useJobErrorToast('models-job', runner.error);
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
      showUnloadError(e);
    } finally {
      setBusyId(null);
    }
  }

  /** Removes the model; resolves to whether the daemon accepted it (errors are toasted). */
  async function remove(id: string, deleteFile: boolean): Promise<boolean> {
    if (!client) return false;
    try {
      const r = await client.removeModel(id, deleteFile);
      toast.success(`Модель ${r.removed} удалена${r.was_loaded ? ' (была загружена)' : ''}`);
      models.refetch();
      return true;
    } catch (e) {
      showRemoveError(e);
      return false;
    }
  }

  async function askRemove(m: ModelStatus) {
    // A file Nano owns needs a choice (delete the weights too?) — a control inside the
    // confirmation, so it keeps its own AlertDialog. Otherwise it is a plain confirmation.
    if (ownsWeights(m)) return setRemoving(m);
    const id = m.record.spec.id;
    const ok = await confirm({
      title: `Удалить модель ${id}?`,
      description:
        'Демон выгрузит её (если загружена) и уберёт из реестра. Файл весов останется на месте.',
      confirmLabel: 'Удалить',
      destructive: true,
    });
    if (ok) await remove(id, false);
  }

  // The table reaches the panel's edges; the empty and error states keep the panel padding.
  const bare = models.data ? models.data.length > 0 : !models.error;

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
      {runner.job && <JobCard job={runner.job} onCancel={() => void runner.cancel()} />}
      <SectionPanel
        title="Реестр моделей"
        subtitle="Модели, известные демону. Загружает в память только демон; Desktop лишь просит его об этом."
        bodyClassName={bare ? 'p-0' : 'flex flex-col'}
      >
        <QueryView
          state={models}
          isEmpty={(d) => d.length === 0}
          skeleton={
            <RegistryTable>
              <TableSkeletonRows columns={7} rows={4} />
            </RegistryTable>
          }
          empty={{
            icon: <Layers className="size-6" aria-hidden />,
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
            <RegistryTable>
              {list.map((m) => {
                const sp = m.record.spec;
                const st = m.state.state;
                const loaded = st === 'loaded' || st === 'busy';
                const stateDetail = typeof m.state.detail === 'string' ? m.state.detail : null;
                const badge = <Badge variant={stateVariant(st)}>{modelStateLabel(st)}</Badge>;
                return (
                  <TableRow key={sp.id}>
                    <TableCell data-selectable>
                      <TableText value={sp.id} className="font-medium" />
                      {sp.display_name && sp.display_name !== sp.id && (
                        <TableText
                          value={sp.display_name}
                          className="text-xs text-muted-foreground"
                        />
                      )}
                    </TableCell>
                    <TableCell>
                      <TableText value={sp.architecture} />
                    </TableCell>
                    <TableCell>
                      <TableText value={sp.quantization} />
                    </TableCell>
                    <TableCell className="text-right tabular-nums">
                      <span className="block truncate">
                        {bytes(sp.size_bytes)}
                        {sp.parameters ? (
                          <span className="text-xs text-muted-foreground">
                            {' '}
                            · {num(sp.parameters / 1e9, 1)}B
                          </span>
                        ) : null}
                      </span>
                    </TableCell>
                    <TableCell>
                      <TableText value={sp.tier} />
                    </TableCell>
                    <TableCell>
                      {stateDetail ? (
                        <Tooltip>
                          <TooltipTrigger asChild>
                            <span
                              tabIndex={0}
                              className="inline-flex rounded-full outline-none focus-visible:ring-4 focus-visible:ring-ring/20"
                            >
                              {badge}
                            </span>
                          </TooltipTrigger>
                          <TooltipContent>{stateDetail}</TooltipContent>
                        </Tooltip>
                      ) : (
                        badge
                      )}
                    </TableCell>
                    <TableCell>
                      <div className="flex justify-end gap-1">
                        <IconAction label={`Подробнее о ${sp.id}`} onClick={() => setDetail(sp.id)}>
                          <Info aria-hidden />
                        </IconAction>
                        {loaded ? (
                          <IconAction
                            label={`Выгрузить ${sp.id}`}
                            loading={busyId === sp.id}
                            onClick={() => void unload(sp.id)}
                          >
                            <PowerOff aria-hidden />
                          </IconAction>
                        ) : (
                          <IconAction
                            label={`Загрузить ${sp.id}`}
                            disabled={runner.active}
                            onClick={() => client && void runner.run(() => client.loadModel(sp.id))}
                          >
                            <Power aria-hidden />
                          </IconAction>
                        )}
                        <IconAction label={`Удалить ${sp.id}`} onClick={() => void askRemove(m)}>
                          <Trash2 aria-hidden />
                        </IconAction>
                      </div>
                    </TableCell>
                  </TableRow>
                );
              })}
            </RegistryTable>
          )}
        </QueryView>
      </SectionPanel>

      {adding && (
        <AddModelDialog
          onClose={() => setAdding(false)}
          dataDir={system.data?.data_dir ?? null}
          busy={runner.active}
          onSubmit={(req) => {
            setAdding(false);
            if (client) void runner.run(() => client.addModel(req));
          }}
        />
      )}
      {detail !== null && <ModelDetailDialog id={detail} onClose={() => setDetail(null)} />}
      {removing && (
        <RemoveModelDialog
          id={removing.record.spec.id}
          onClose={() => setRemoving(null)}
          onConfirm={async (deleteFile) => {
            if (await remove(removing.record.spec.id, deleteFile)) setRemoving(null);
          }}
        />
      )}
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
  onClose,
  onSubmit,
  dataDir,
  busy,
}: {
  onClose: () => void;
  onSubmit: (req: AddModelRequest) => void;
  dataDir: string | null;
  /** Another daemon job of this screen is still running. */
  busy: boolean;
}) {
  const [path, setPath] = useState('');
  const [id, setId] = useState('');
  const [name, setName] = useState('');
  const [sha, setSha] = useState('');
  const [mode, setMode] = useState<NonNullable<AddModelRequest['mode']>>('in_place');
  const [tier, setTier] = useState<NeuralTier | 'none'>('none');
  const [submitted, setSubmitted] = useState(false);
  const pathError = path.trim().toLowerCase().endsWith('.gguf') ? null : 'Нужен путь к файлу .gguf';
  const showPathError = submitted ? pathError : null;

  return (
    <Modal size="lg" title="Импорт локальной GGUF-модели" onClose={onClose}>
      <form
        className="flex flex-col gap-4"
        noValidate
        onSubmit={(e) => {
          e.preventDefault();
          setSubmitted(true);
          if (pathError || busy) return;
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
        <p className="text-sm text-muted-foreground">
          Путь на машине демона внутри каталога моделей
          {dataDir ? (
            <>
              {' '}
              (по умолчанию{' '}
              <code className="font-mono text-xs" data-selectable>
                {dataDir}/models
              </code>
              )
            </>
          ) : null}
          . Файлы вне него API не принимает: их импортирует CLI —{' '}
          <code className="font-mono text-xs" data-selectable>
            jafari-nano models add &lt;путь&gt;
          </code>
          . Хэширование крупного файла занимает секунды — это задача с прогрессом.
        </p>
        <div className="flex flex-col gap-2">
          <Label htmlFor="m-path">Путь к .gguf</Label>
          <Input
            id="m-path"
            value={path}
            onChange={(e) => setPath(e.target.value)}
            spellCheck={false}
            placeholder="/…/models/qwen.gguf"
            aria-invalid={showPathError ? true : undefined}
          />
          <FieldError>{showPathError}</FieldError>
        </div>
        <div className="grid grid-cols-2 gap-4">
          <div className="flex flex-col gap-2">
            <Label htmlFor="m-id">Идентификатор</Label>
            <Input
              id="m-id"
              value={id}
              onChange={(e) => setId(e.target.value)}
              placeholder="из имени файла"
              spellCheck={false}
            />
          </div>
          <div className="flex flex-col gap-2">
            <Label htmlFor="m-name">Название</Label>
            <Input
              id="m-name"
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="необязательно"
            />
          </div>
        </div>
        <div className="grid grid-cols-2 gap-4">
          <div className="flex flex-col gap-2">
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
          <div className="flex flex-col gap-2">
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
        <div className="flex flex-col gap-2">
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
        {busy && (
          <p className="text-xs text-muted-foreground">
            Идёт другая задача этого раздела — импорт станет доступен, когда она завершится.
          </p>
        )}
        <div className="flex items-center justify-between gap-2">
          <Button type="button" variant="outline" onClick={onClose}>
            Отмена
          </Button>
          <Button type="submit" disabled={busy}>
            <Download aria-hidden />
            Импортировать
          </Button>
        </div>
      </form>
    </Modal>
  );
}

/**
 * Removing a model whose weight file Nano owns: the confirmation carries a control (delete
 * the file too?), which `useConfirm` cannot hold — the kit `AlertDialog` (DESIGN_MIGRATION §2.2).
 */
function RemoveModelDialog({
  id,
  onClose,
  onConfirm,
}: {
  id: string;
  onClose: () => void;
  onConfirm: (deleteFile: boolean) => Promise<void>;
}) {
  const [deleteFile, setDeleteFile] = useState(false);
  const [busy, setBusy] = useState(false);
  return (
    <AlertDialog open onOpenChange={(o) => !o && onClose()}>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>Удалить модель {id}?</AlertDialogTitle>
          <AlertDialogDescription>
            Демон выгрузит её (если загружена) и уберёт из реестра. Файл весов принадлежит Nano и
            может быть удалён.
          </AlertDialogDescription>
        </AlertDialogHeader>
        <div className="flex items-center gap-2">
          <Checkbox
            id="m-delete-file"
            checked={deleteFile}
            onCheckedChange={(v) => setDeleteFile(v === true)}
          />
          <Label htmlFor="m-delete-file">Удалить и файл весов</Label>
        </div>
        <AlertDialogFooter>
          <AlertDialogCancel>Отмена</AlertDialogCancel>
          <Button
            variant="destructive"
            loading={busy}
            onClick={async () => {
              setBusy(true);
              try {
                await onConfirm(deleteFile);
              } finally {
                setBusy(false);
              }
            }}
          >
            Удалить
          </Button>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}
