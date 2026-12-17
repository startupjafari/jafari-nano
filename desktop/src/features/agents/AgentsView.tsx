import { useState } from 'react';
import { Bot, Pencil, Play, Plug, Plus, RefreshCw, Trash2 } from 'lucide-react';
import { toast } from 'sonner';

import { deleteAgent, listAgents, type Agent } from '../../api/agents';
import { useApiErrorToast } from '../../components/errors';
import { Page } from '../../components/Page';
import { QueryView } from '../../components/states';
import { useConnection } from '../../daemon/store';
import { useApi } from '../../hooks/useApi';
import { num } from '../../lib/format';
import { useT } from '../../shared/lib/i18n';
import { Badge } from '../../shared/ui/badge';
import { Button } from '../../shared/ui/button';
import { Card } from '../../shared/ui/card';
import { useConfirm } from '../../shared/ui/confirm-dialog';
import { SegmentedTabs } from '../../shared/ui/segmented-tabs';
import { Skeleton } from '../../shared/ui/skeleton';
import { AgentDialog } from './AgentDialog';
import { McpTab } from './McpTab';
import { agentsMessages } from './messages';
import { RunPanel } from './RunPanel';

type Tab = 'agents' | 'mcp';

/** Tool chips shown on a card before «+N». */
const CHIPS = 6;

/**
 * Agents: the daemon's agents (`/api/v1/agents`) — list, create/edit/delete, run with a
 * streamed transcript and the run history — and the MCP server (`/api/v1/mcp`) with
 * ready-made client configurations. Create/edit/delete need an admin key: the buttons are
 * always shown, a refusal (403) comes back as a toast with the daemon's reason.
 */
export function AgentsView() {
  const t = useT(agentsMessages);
  const client = useConnection((s) => s.client);
  const confirm = useConfirm();
  const { show } = useApiErrorToast('agents-delete');
  const [tab, setTab] = useState<Tab>('agents');
  const [mcpKey, setMcpKey] = useState(0);
  const [editing, setEditing] = useState<Agent | 'new' | null>(null);
  const [running, setRunning] = useState<Agent | null>(null);
  const [deleting, setDeleting] = useState<string | null>(null);
  const agents = useApi((c, signal) => listAgents(c, { signal }), []);

  async function remove(a: Agent) {
    const ok = await confirm({
      title: t('delete.title', { name: a.name }),
      description: t('delete.desc'),
      confirmLabel: t('delete.confirm'),
      destructive: true,
    });
    if (!ok || !client) return;
    setDeleting(a.id);
    try {
      await deleteAgent(client, a.id);
      toast.success(t('delete.done', { name: a.name }));
      agents.refetch();
    } catch (e) {
      show(e);
    } finally {
      setDeleting(null);
    }
  }

  if (running) {
    return (
      <Page
        id="agents"
        fill
        onBack={() => {
          setRunning(null);
          agents.refetch();
        }}
      >
        <RunPanel key={running.id} agent={running} />
      </Page>
    );
  }

  return (
    <Page
      id="agents"
      tabs={
        <SegmentedTabs
          items={[
            { value: 'agents' as const, label: t('tab.agents'), icon: Bot },
            { value: 'mcp' as const, label: t('tab.mcp'), icon: Plug },
          ]}
          value={tab}
          onChange={setTab}
          aria-label={t('tab.aria')}
        />
      }
      actions={
        <>
          <Button
            size="md"
            variant="outline"
            onClick={() => (tab === 'agents' ? agents.refetch() : setMcpKey((k) => k + 1))}
          >
            <RefreshCw aria-hidden />
            {t('refresh')}
          </Button>
          {tab === 'agents' && (
            <Button size="md" onClick={() => setEditing('new')}>
              <Plus aria-hidden />
              {t('create')}
            </Button>
          )}
        </>
      }
    >
      {tab === 'mcp' ? (
        <McpTab key={mcpKey} />
      ) : (
        <QueryView
          state={agents}
          isEmpty={(d) => d.length === 0}
          skeleton={
            <div className="grid gap-4 md:grid-cols-2 2xl:grid-cols-3">
              {[0, 1, 2, 3].map((i) => (
                <Skeleton key={i} className="h-44 rounded-xl" />
              ))}
            </div>
          }
          empty={{
            icon: <Bot className="size-6" aria-hidden />,
            title: t('list.empty'),
            description: t('list.emptyDesc'),
            action: (
              <Button variant="outline" size="md" onClick={() => setEditing('new')}>
                <Plus aria-hidden />
                {t('create')}
              </Button>
            ),
          }}
        >
          {(list) => (
            <ul className="grid gap-4 md:grid-cols-2 2xl:grid-cols-3" data-agents="">
              {list.map((a) => (
                <li key={a.id} className="flex">
                  <AgentCard
                    agent={a}
                    deleting={deleting === a.id}
                    onRun={() => setRunning(a)}
                    onEdit={() => setEditing(a)}
                    onDelete={() => void remove(a)}
                  />
                </li>
              ))}
            </ul>
          )}
        </QueryView>
      )}

      {editing !== null && (
        <AgentDialog
          agent={editing === 'new' ? null : editing}
          onClose={() => setEditing(null)}
          onSaved={(saved, created) => {
            setEditing(null);
            toast.success(t(created ? 'form.created' : 'form.saved', { name: saved.name }));
            agents.refetch();
          }}
        />
      )}
    </Page>
  );
}

function AgentCard({
  agent: a,
  deleting,
  onRun,
  onEdit,
  onDelete,
}: {
  agent: Agent;
  deleting: boolean;
  onRun: () => void;
  onEdit: () => void;
  onDelete: () => void;
}) {
  const t = useT(agentsMessages);
  const extra = a.tools.length - CHIPS;
  return (
    <Card size="sm" className="flex-1 px-(--card-spacing)" data-agent={a.id}>
      <div className="flex items-start gap-3">
        <div className="flex size-10 shrink-0 items-center justify-center rounded-lg bg-primary/10 text-primary">
          <Bot className="size-5" aria-hidden />
        </div>
        <div className="flex min-w-0 flex-1 flex-col gap-1">
          <div className="flex min-w-0 items-center gap-2">
            <p className="truncate text-sm font-semibold" title={a.name}>
              {a.name}
            </p>
            {a.preset && <Badge variant="info">{t('card.preset')}</Badge>}
          </div>
          <span className="truncate font-mono text-xs text-muted-foreground" data-selectable>
            {a.id}
          </span>
        </div>
      </div>

      <p className={a.description ? 'line-clamp-2 text-sm' : 'text-sm text-muted-foreground'}>
        {a.description || t('card.noDescription')}
      </p>

      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted-foreground">
        {a.model ? (
          <code className="font-mono text-foreground" data-selectable>
            {a.model}
          </code>
        ) : (
          <span>{t('card.autoModel')}</span>
        )}
        <span>{t('card.maxSteps', { count: a.max_steps })}</span>
        <span>{t('card.temperature', { value: num(a.temperature, 2) })}</span>
      </div>

      <div className="flex flex-col gap-1">
        <span className="text-xs text-muted-foreground">
          {a.tools.length > 0 ? t('card.tools', { count: a.tools.length }) : t('card.noTools')}
        </span>
        {a.tools.length > 0 && (
          <div className="flex flex-wrap gap-1" data-tool-chips="">
            {a.tools.slice(0, CHIPS).map((name) => (
              <Badge key={name} variant="outline" className="font-mono">
                {name}
              </Badge>
            ))}
            {extra > 0 && (
              <Badge variant="secondary" title={a.tools.slice(CHIPS).join(', ')}>
                +{extra}
              </Badge>
            )}
          </div>
        )}
      </div>

      <div className="mt-auto flex flex-wrap items-center gap-2 border-t border-border pt-3">
        <Button size="sm" variant="secondary" onClick={onRun}>
          <Play aria-hidden />
          {t('card.run')}
        </Button>
        <Button size="sm" variant="ghost" onClick={onEdit}>
          <Pencil aria-hidden />
          {t('card.edit')}
        </Button>
        <Button
          size="sm"
          variant="ghost"
          className="ml-auto text-destructive hover:text-destructive"
          loading={deleting}
          onClick={onDelete}
        >
          <Trash2 aria-hidden />
          {t('card.delete')}
        </Button>
      </div>
    </Card>
  );
}
