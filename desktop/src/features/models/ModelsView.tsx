import { useEffect, useState, type ComponentProps, type ReactNode } from 'react';
import {
  Copy,
  Download,
  FolderInput,
  FolderOutput,
  Info,
  Layers,
  MoreHorizontal,
  MoveRight,
  Pencil,
  Power,
  PowerOff,
  Trash2,
} from 'lucide-react';
import { toast } from 'sonner';

import type { Job } from '../../api/types';
import { useUi } from '../../app/ui-store';
import type { AddModelRequest, ModelStatus, NeuralTier } from '../../api/types';
import { JobCard, useJobRunner } from '../../components/JobCard';
import { Page } from '../../components/Page';
import { ServerPathField } from '../../components/ServerPath';
import { useApiErrorToast } from '../../components/errors';
import { QueryView } from '../../components/states';
import { useJobErrorToast } from '../../components/useJobErrorToast';
import { useConnection } from '../../daemon/store';
import { useApi } from '../../hooks/useApi';
import { bytes, modelStateLabel, num } from '../../lib/format';
import { useT, type Translate } from '../../shared/lib/i18n';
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
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '../../shared/ui/dropdown-menu';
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
import { FormatCell } from './FormatBadges';
import { ModelActionDialog, type ModelAction } from './ModelActions';
import { LicensePendingBadge } from './LicenseAccept';
import { ModelDetailDialog, type DetailTab } from './ModelDetailDialog';
import {
  isAbsoluteServerPath,
  isEndpoint,
  isRuntimePending,
  needsLicenseAcceptance,
  ownsWeights,
  stateDetail,
} from './library';
import { modelsMessages } from './messages';

type T = Translate<typeof modelsMessages.ru>;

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
  const t = useT(modelsMessages);
  return (
    <Table fixed cols={['22%', '14%', '14%', '10%', '14%', '12%', '14%']}>
      <TableHeader>
        <TableRow>
          <TableHead className="truncate">{t('col.model')}</TableHead>
          <TableHead className="truncate">{t('col.format')}</TableHead>
          <TableHead className="truncate">{t('col.arch')}</TableHead>
          <TableHead className="truncate">{t('col.quant')}</TableHead>
          <TableHead numeric className="truncate">
            {t('col.size')}
          </TableHead>
          <TableHead className="truncate">{t('col.state')}</TableHead>
          <TableHead>
            <span className="sr-only">{t('col.actions')}</span>
          </TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>{children}</TableBody>
    </Table>
  );
}

function jobDoneText(t: T, job: Job): string {
  switch (job.kind) {
    case 'model_add':
      return t('done.add');
    case 'model_load':
      return t('done.load');
    case 'model_clone':
      return t('done.clone');
    case 'model_move':
      return t('done.move');
    case 'model_export':
      return t('done.export');
    default:
      return t('done.job');
  }
}

export function ModelsView() {
  const t = useT(modelsMessages);
  const client = useConnection((s) => s.client);
  const confirm = useConfirm();
  const { show: showUnloadError } = useApiErrorToast('model-unload');
  const { show: showRemoveError } = useApiErrorToast('model-remove');
  const models = useApi((c, signal) => c.models({ signal }), [], { intervalMs: 10_000 });
  const system = useApi((c, signal) => c.system({ signal }), []);
  const runner = useJobRunner((job) => {
    if (job.state === 'succeeded') toast.success(jobDoneText(t, job));
    models.refetch();
  });
  useJobErrorToast('models-job', runner.error);
  const [adding, setAdding] = useState(false);
  // A card another section asked to open (the Playground's license notice) opens on arrival.
  const [detail, setDetail] = useState<{ id: string; tab: DetailTab } | null>(
    () => useUi.getState().modelRequest,
  );
  useEffect(() => useUi.setState({ modelRequest: null }), []);
  const [removing, setRemoving] = useState<ModelStatus | null>(null);
  const [action, setAction] = useState<{ kind: ModelAction; model: ModelStatus } | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);

  async function unload(id: string) {
    if (!client) return;
    setBusyId(id);
    try {
      await client.unloadModel(id);
      toast.success(t('unloaded', { id }));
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
      toast.success(
        r.was_loaded ? t('removedLoaded', { id: r.removed }) : t('removed', { id: r.removed }),
      );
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
      title: t('remove.title', { id }),
      description: t('remove.keepFile'),
      confirmLabel: t('remove.ok'),
      destructive: true,
    });
    if (ok) await remove(id, false);
  }

  // The table reaches the panel's edges; the empty and error states keep the panel padding.
  const bare = models.data ? models.data.length > 0 : !models.error;
  const importButton = (variant: 'default' | 'outline') => (
    <Button size="md" variant={variant} onClick={() => setAdding(true)} disabled={!client}>
      <FolderInput aria-hidden />
      {t('import.button')}
    </Button>
  );

  return (
    <Page id="models" actions={importButton('default')}>
      {runner.job && <JobCard job={runner.job} onCancel={() => void runner.cancel()} />}
      <SectionPanel
        title={t('registry.title')}
        subtitle={t('registry.subtitle')}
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
            title: t('empty.title'),
            description: t('empty.description', { cmd: 'jafari-nano models add <path>' }),
            action: importButton('outline'),
          }}
        >
          {(list) => (
            <RegistryTable>
              {list.map((m) => {
                const sp = m.record.spec;
                const st = m.state.state;
                const loaded = st === 'loaded' || st === 'busy';
                const detailText = stateDetail(m.state);
                const badge = <Badge variant={stateVariant(st)}>{modelStateLabel(st)}</Badge>;
                const pending = isRuntimePending(m);
                const files = !isEndpoint(m);
                return (
                  <TableRow key={sp.id} data-model={sp.id}>
                    <TableCell data-selectable>
                      <TableText value={sp.id} className="font-medium" />
                      {sp.display_name && sp.display_name !== sp.id && (
                        <TableText
                          value={sp.display_name}
                          className="text-xs text-muted-foreground"
                        />
                      )}
                      {needsLicenseAcceptance(m.record) && (
                        <div className="mt-1 -ml-1">
                          <LicensePendingBadge
                            onOpen={() => setDetail({ id: sp.id, tab: 'license' })}
                          />
                        </div>
                      )}
                    </TableCell>
                    <TableCell>
                      <FormatCell m={m} />
                    </TableCell>
                    <TableCell>
                      <TableText value={sp.architecture} />
                    </TableCell>
                    <TableCell>
                      <TableText value={sp.quantization} />
                    </TableCell>
                    <TableCell className="text-right tabular-nums">
                      <span className="block truncate">{bytes(sp.size_bytes)}</span>
                      {sp.parameters ? (
                        <span className="block truncate text-xs text-muted-foreground">
                          {t('paramsB', { value: num(sp.parameters / 1e9, 1) })}
                        </span>
                      ) : null}
                    </TableCell>
                    <TableCell>
                      {detailText ? (
                        <Tooltip>
                          <TooltipTrigger asChild>
                            <span
                              tabIndex={0}
                              className="inline-flex rounded-full outline-none focus-visible:ring-4 focus-visible:ring-ring/20"
                            >
                              {badge}
                            </span>
                          </TooltipTrigger>
                          <TooltipContent>{detailText}</TooltipContent>
                        </Tooltip>
                      ) : (
                        badge
                      )}
                    </TableCell>
                    <TableCell>
                      <div className="flex justify-end gap-1">
                        <IconAction
                          label={t('action.details', { id: sp.id })}
                          onClick={() => setDetail({ id: sp.id, tab: 'overview' })}
                        >
                          <Info aria-hidden />
                        </IconAction>
                        {loaded ? (
                          <IconAction
                            label={t('action.unload', { id: sp.id })}
                            loading={busyId === sp.id}
                            onClick={() => void unload(sp.id)}
                          >
                            <PowerOff aria-hidden />
                          </IconAction>
                        ) : pending ? null : (
                          <IconAction
                            label={t('action.load', { id: sp.id })}
                            disabled={runner.active}
                            onClick={() => client && void runner.run(() => client.loadModel(sp.id))}
                          >
                            <Power aria-hidden />
                          </IconAction>
                        )}
                        <DropdownMenu>
                          <Tooltip>
                            <TooltipTrigger asChild>
                              <DropdownMenuTrigger asChild>
                                <Button
                                  size="sm"
                                  variant="ghost"
                                  icon
                                  aria-label={t('action.more', { id: sp.id })}
                                >
                                  <MoreHorizontal aria-hidden />
                                </Button>
                              </DropdownMenuTrigger>
                            </TooltipTrigger>
                            <TooltipContent>{t('action.more', { id: sp.id })}</TooltipContent>
                          </Tooltip>
                          <DropdownMenuContent align="end">
                            <DropdownMenuItem
                              onSelect={() => setAction({ kind: 'rename', model: m })}
                            >
                              <Pencil aria-hidden />
                              {t('rename.menu')}
                            </DropdownMenuItem>
                            {files && (
                              <>
                                <DropdownMenuItem
                                  disabled={runner.active}
                                  onSelect={() => setAction({ kind: 'clone', model: m })}
                                >
                                  <Copy aria-hidden />
                                  {t('clone.menu')}
                                </DropdownMenuItem>
                                <DropdownMenuItem
                                  disabled={runner.active}
                                  onSelect={() => setAction({ kind: 'move', model: m })}
                                >
                                  <MoveRight aria-hidden />
                                  {t('move.menu')}
                                </DropdownMenuItem>
                                <DropdownMenuItem
                                  disabled={runner.active}
                                  onSelect={() => setAction({ kind: 'export', model: m })}
                                >
                                  <FolderOutput aria-hidden />
                                  {t('export.menu')}
                                </DropdownMenuItem>
                              </>
                            )}
                            <DropdownMenuSeparator />
                            <DropdownMenuItem
                              variant="destructive"
                              onSelect={() => void askRemove(m)}
                            >
                              <Trash2 aria-hidden />
                              {t('remove.menu')}
                            </DropdownMenuItem>
                          </DropdownMenuContent>
                        </DropdownMenu>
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
      {detail !== null && (
        <ModelDetailDialog
          id={detail.id}
          initialTab={detail.tab}
          onClose={() => setDetail(null)}
          onChanged={models.refetch}
        />
      )}
      {action && (
        <ModelActionDialog
          kind={action.kind}
          model={action.model}
          busy={runner.active}
          onClose={() => setAction(null)}
          onRenamed={() => {
            setAction(null);
            models.refetch();
          }}
          onStart={(start) => {
            setAction(null);
            void runner.run(start);
          }}
        />
      )}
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

const TIERS: (NeuralTier | 'none')[] = ['none', 'small', 'standard', 'deep'];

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
  const t = useT(modelsMessages);
  const [path, setPath] = useState('');
  const [id, setId] = useState('');
  const [name, setName] = useState('');
  const [sha, setSha] = useState('');
  const [mode, setMode] = useState<NonNullable<AddModelRequest['mode']>>('in_place');
  const [tier, setTier] = useState<NeuralTier | 'none'>('none');
  const [submitted, setSubmitted] = useState(false);
  // The daemon detects the format (`ModelSet::detect`: GGUF file, safetensors directory,
  // `.jng` set) and checks the allowed directories; the UI only rejects what never works.
  const pathError = !path.trim()
    ? t('import.pathRequired')
    : !isAbsoluteServerPath(path)
      ? t('import.pathAbsolute')
      : null;
  const showPathError = submitted ? pathError : null;

  return (
    <Modal size="lg" title={t('import.title')} onClose={onClose}>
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
          {dataDir ? t('import.introDir', { dir: `${dataDir}/models` }) : t('import.intro')}{' '}
          {t('import.cli', { cmd: 'jafari-nano models add <path>' })}
        </p>
        <ServerPathField
          id="m-path"
          label={t('import.path')}
          value={path}
          onChange={setPath}
          placeholder="/srv/nano/models/qwen.gguf"
          error={showPathError}
          hint={t('import.pathHint')}
        />
        <div className="grid grid-cols-2 gap-4">
          <div className="flex flex-col gap-2">
            <Label htmlFor="m-id">{t('import.id')}</Label>
            <Input
              id="m-id"
              value={id}
              onChange={(e) => setId(e.target.value)}
              placeholder={t('import.idPlaceholder')}
              spellCheck={false}
            />
          </div>
          <div className="flex flex-col gap-2">
            <Label htmlFor="m-name">{t('import.name')}</Label>
            <Input
              id="m-name"
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder={t('optional')}
            />
          </div>
        </div>
        <div className="grid grid-cols-2 gap-4">
          <div className="flex flex-col gap-2">
            <Label htmlFor="m-mode">{t('import.mode')}</Label>
            <Select value={mode} onValueChange={(v) => setMode(v as typeof mode)}>
              <SelectTrigger id="m-mode">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="in_place">{t('import.mode.in_place')}</SelectItem>
                <SelectItem value="copy">{t('import.mode.copy')}</SelectItem>
                <SelectItem value="hardlink">{t('import.mode.hardlink')}</SelectItem>
                <SelectItem value="move">{t('import.mode.move')}</SelectItem>
              </SelectContent>
            </Select>
          </div>
          <div className="flex flex-col gap-2">
            <Label htmlFor="m-tier">{t('import.tier')}</Label>
            <Select value={tier} onValueChange={(v) => setTier(v as typeof tier)}>
              <SelectTrigger id="m-tier">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {TIERS.map((v) => (
                  <SelectItem key={v} value={v}>
                    {t(`import.tier.${v}`)}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
        </div>
        <div className="flex flex-col gap-2">
          <Label htmlFor="m-sha">{t('import.sha')}</Label>
          <Input
            id="m-sha"
            value={sha}
            onChange={(e) => setSha(e.target.value)}
            placeholder={t('optional')}
            spellCheck={false}
            className="font-mono"
          />
        </div>
        {busy && <p className="text-xs text-muted-foreground">{t('import.busy')}</p>}
        <div className="flex items-center justify-between gap-2">
          <Button type="button" variant="outline" onClick={onClose}>
            {t('cancel')}
          </Button>
          <Button type="submit" disabled={busy}>
            <Download aria-hidden />
            {t('import.submit')}
          </Button>
        </div>
      </form>
    </Modal>
  );
}

/**
 * Removing a model whose weight files Nano owns: the confirmation carries a control (delete
 * the files too?), which `useConfirm` cannot hold — the kit `AlertDialog`.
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
  const t = useT(modelsMessages);
  const [deleteFile, setDeleteFile] = useState(false);
  const [busy, setBusy] = useState(false);
  return (
    <AlertDialog open onOpenChange={(o) => !o && onClose()}>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>{t('remove.title', { id })}</AlertDialogTitle>
          <AlertDialogDescription>{t('remove.owned')}</AlertDialogDescription>
        </AlertDialogHeader>
        <div className="flex items-center gap-2">
          <Checkbox
            id="m-delete-file"
            checked={deleteFile}
            onCheckedChange={(v) => setDeleteFile(v === true)}
          />
          <Label htmlFor="m-delete-file">{t('remove.deleteFile')}</Label>
        </div>
        <AlertDialogFooter>
          <AlertDialogCancel>{t('cancel')}</AlertDialogCancel>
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
            {t('remove.ok')}
          </Button>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}
