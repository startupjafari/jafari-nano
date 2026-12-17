import { Copy, KeyRound, Plug, PlugZap, TriangleAlert } from 'lucide-react';
import { toast } from 'sonner';

import { getMcp, type McpInfo } from '../../api/agents';
import { QueryView } from '../../components/states';
import { useApi } from '../../hooks/useApi';
import { useT, type Translate } from '../../shared/lib/i18n';
import { Alert, AlertDescription, AlertTitle } from '../../shared/ui/alert';
import { Badge } from '../../shared/ui/badge';
import { Button } from '../../shared/ui/button';
import { CodeBlock } from '../../shared/ui/code-block';
import { KeyValueList } from '../../shared/ui/key-value-list';
import { SectionPanel } from '../../shared/ui/section-panel';
import { Skeleton } from '../../shared/ui/skeleton';
import { agentsMessages } from './messages';
import { toolText } from './tool-text';
import {
  API_KEY_ENV,
  API_KEY_PLACEHOLDER,
  CLAUDE_DESKTOP_FILE,
  CURSOR_FILE,
  STDIO_COMMAND,
  claudeCodeCommands,
  claudeDesktopConfig,
  commandLine,
  cursorConfig,
  terminalEntry,
} from './snippets';

const tech = (v: string) => (
  <code className="font-mono text-xs" data-selectable>
    {v}
  </code>
);

/** The MCP server of the daemon (`GET /api/v1/mcp`) and how to connect clients to it. */
export function McpTab() {
  const t = useT(agentsMessages);
  const mcp = useApi((c, signal) => getMcp(c, { signal }), []);
  return (
    <QueryView
      state={mcp}
      skeleton={
        <div className="flex flex-col gap-4">
          <Skeleton className="min-h-40 rounded-xl" />
          <div className="grid gap-4 lg:grid-cols-2">
            <Skeleton className="min-h-48 rounded-xl" />
            <Skeleton className="min-h-48 rounded-xl" />
          </div>
        </div>
      }
    >
      {(d) => <McpDetails d={d} t={t} />}
    </QueryView>
  );
}

function McpDetails({ d, t }: { d: McpInfo; t: Translate<typeof agentsMessages.ru> }) {
  const auth = d.auth_required;
  const code = claudeCodeCommands(d.http_url, auth);
  return (
    <div className="flex flex-col gap-4" data-mcp="">
      {!d.enabled && (
        <Alert variant="warning" data-mcp-disabled="">
          <TriangleAlert aria-hidden />
          <AlertDescription>{t('mcp.disabledHint')}</AlertDescription>
        </Alert>
      )}

      <SectionPanel title={t('mcp.title')} subtitle={t('mcp.subtitle')}>
        <KeyValueList
          items={[
            [
              t('mcp.status'),
              d.enabled ? (
                <Badge variant="success">
                  <PlugZap className="size-3" aria-hidden />
                  {t('mcp.enabled')}
                </Badge>
              ) : (
                <Badge variant="secondary">
                  <Plug className="size-3" aria-hidden />
                  {t('mcp.disabled')}
                </Badge>
              ),
            ],
            [t('mcp.server'), tech(`${d.server_name} ${d.server_version}`)],
            [t('mcp.protocol'), tech(d.protocol_version)],
            [t('mcp.httpUrl'), tech(d.http_url)],
            [t('mcp.stdio'), tech(commandLine(d.stdio.command, d.stdio.args))],
            [
              t('mcp.auth'),
              auth ? (
                <Badge variant="warning">
                  <KeyRound className="size-3" aria-hidden />
                  {t('mcp.authRequired')}
                </Badge>
              ) : (
                <Badge variant="secondary">{t('mcp.authNone')}</Badge>
              ),
            ],
          ]}
        />
      </SectionPanel>

      {auth && (
        <Alert variant="info" data-mcp-auth="">
          <KeyRound aria-hidden />
          <AlertTitle>{t('mcp.authTitle')}</AlertTitle>
          <AlertDescription>
            {t('mcp.authNote', { placeholder: API_KEY_PLACEHOLDER, env: API_KEY_ENV })}
          </AlertDescription>
        </Alert>
      )}

      <SectionPanel title={t('mcp.clientsTitle')} subtitle={t('mcp.clientsSubtitle')}>
        <div className="flex flex-col gap-6">
          <Snippet
            id="claude-desktop"
            title="Claude Desktop"
            hint={t('snip.claudeDesktopHint', { file: CLAUDE_DESKTOP_FILE, cmd: STDIO_COMMAND })}
            blocks={[[CLAUDE_DESKTOP_FILE, claudeDesktopConfig(auth)]]}
          />
          <Snippet
            id="claude-code"
            title="Claude Code"
            hint={t('snip.claudeCodeHint')}
            blocks={[
              [t('snip.http'), code.http],
              [t('snip.stdio'), code.stdio],
            ]}
          />
          <Snippet
            id="cursor"
            title="Cursor"
            hint={t('snip.cursorHint', { file: CURSOR_FILE })}
            blocks={[[CURSOR_FILE, cursorConfig(d.http_url, auth)]]}
          />
          <Snippet
            id="jafari-terminal"
            title="Jafari Terminal"
            hint={t('snip.terminalHint')}
            blocks={[[t('snip.stdio'), terminalEntry(auth)]]}
          />
        </div>
      </SectionPanel>

      <div className="grid items-start gap-4 lg:grid-cols-2">
        <SectionPanel title={t('mcp.toolsTitle')} subtitle={t('mcp.toolsSubtitle')}>
          {d.tools.length === 0 ? (
            <p className="text-sm text-muted-foreground">{t('mcp.noTools')}</p>
          ) : (
            <ul className="flex flex-col gap-2" data-mcp-tools="">
              {d.tools.map((x) => {
                const text = toolText(t, x);
                return (
                  <li
                    key={x.name}
                    className="flex flex-col gap-1 border-b border-border pb-2 last:border-b-0 last:pb-0"
                    data-mcp-tool={x.name}
                  >
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-sm font-medium">{text.title}</span>
                      <code className="font-mono text-xs text-muted-foreground" data-selectable>
                        {x.name}
                      </code>
                      {x.admin_only && <Badge variant="warning">{t('badge.admin')}</Badge>}
                    </div>
                    {text.description && (
                      <p className="text-xs text-muted-foreground">{text.description}</p>
                    )}
                  </li>
                );
              })}
            </ul>
          )}
        </SectionPanel>
        <SectionPanel title={t('mcp.resourcesTitle')} subtitle={t('mcp.resourcesSubtitle')}>
          {d.resources.length === 0 ? (
            <p className="text-sm text-muted-foreground">{t('mcp.noResources')}</p>
          ) : (
            <ul className="flex flex-col gap-1" data-mcp-resources="">
              {d.resources.map((r) => (
                <li key={r}>{tech(r)}</li>
              ))}
            </ul>
          )}
        </SectionPanel>
      </div>
    </div>
  );
}

/** One client: name, where it goes, then each snippet with its own «Copy». */
function Snippet({
  id,
  title,
  hint,
  blocks,
}: {
  id: string;
  title: string;
  hint: string;
  /** `[label, code]`: the label names the file or the transport. */
  blocks: [string, string][];
}) {
  const t = useT(agentsMessages);
  async function copy(text: string) {
    try {
      await navigator.clipboard.writeText(text);
      toast.success(t('copied'));
    } catch {
      toast.error(t('clipboardUnavailable'));
    }
  }
  return (
    <div className="flex flex-col gap-2" data-snippet={id}>
      <div className="flex flex-col gap-1">
        <p className="text-sm font-semibold">{title}</p>
        <p className="text-xs text-muted-foreground">{hint}</p>
      </div>
      {blocks.map(([label, text]) => (
        <div key={label} className="flex flex-col gap-1">
          <div className="flex items-center justify-between gap-2">
            <span className="font-mono text-xs text-muted-foreground">{label}</span>
            <Button
              size="sm"
              variant="ghost"
              aria-label={t('copyAria', { what: `${title} — ${label}` })}
              onClick={() => void copy(text)}
            >
              <Copy aria-hidden />
              {t('copy')}
            </Button>
          </div>
          <CodeBlock>{text}</CodeBlock>
        </div>
      ))}
    </div>
  );
}
