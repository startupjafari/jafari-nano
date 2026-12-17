import { useState, type ReactNode } from 'react';
import { ShieldAlert } from 'lucide-react';

import { createAgent, listTools, updateAgent, type Agent, type Tool } from '../../api/agents';
import { useApiErrorToast } from '../../components/errors';
import { ErrorState } from '../../components/states';
import { useConnection } from '../../daemon/store';
import { useApi } from '../../hooks/useApi';
import { useT } from '../../shared/lib/i18n';
import { Alert, AlertDescription } from '../../shared/ui/alert';
import { Badge } from '../../shared/ui/badge';
import { Button } from '../../shared/ui/button';
import { Checkbox } from '../../shared/ui/checkbox';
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
import { Skeleton } from '../../shared/ui/skeleton';
import { Textarea } from '../../shared/ui/textarea';
import { buildAgentBody, emptyForm, formOf, type AgentForm, type FormErrors } from './form';
import { agentsMessages } from './messages';
import { toolText } from './tool-text';

const AUTO = '__auto__';

function Field({
  id,
  label,
  error,
  hint,
  children,
}: {
  id: string;
  label: string;
  error?: string;
  hint?: string;
  children: ReactNode;
}) {
  return (
    <div className="flex flex-col gap-2">
      <Label htmlFor={id}>{label}</Label>
      {children}
      <FieldError>{error}</FieldError>
      {hint && !error ? <p className="text-xs text-muted-foreground">{hint}</p> : null}
    </div>
  );
}

/**
 * Create or edit an agent (`POST /api/v1/agents`, `PUT /api/v1/agents/{id}`). Models come from
 * `GET /api/v1/models` (chat-capable only, plus «choose at run time» = `null`), tools from
 * `GET /api/v1/tools` without the MCP-only ones. Range errors are shown per field; a refusal
 * of the daemon (403 for a non-admin key, 409, 400) is a toast.
 */
export function AgentDialog({
  agent,
  onClose,
  onSaved,
}: {
  /** `null` — a new agent. */
  agent: Agent | null;
  onClose: () => void;
  onSaved: (agent: Agent, created: boolean) => void;
}) {
  const t = useT(agentsMessages);
  const client = useConnection((s) => s.client);
  const { show } = useApiErrorToast('agents-save');
  const create = agent === null;
  const [form, setForm] = useState<AgentForm>(() => (agent ? formOf(agent) : emptyForm()));
  const [errors, setErrors] = useState<FormErrors>({});
  const [saving, setSaving] = useState(false);
  const models = useApi((c, signal) => c.models({ signal }), []);
  const tools = useApi((c, signal) => listTools(c, { signal }), []);

  const set = <K extends keyof AgentForm>(k: K, v: AgentForm[K]) =>
    setForm((f) => ({ ...f, [k]: v }));
  const err = (k: keyof FormErrors) => {
    const e = errors[k];
    return e ? t(e.key, e.vars) : undefined;
  };

  async function submit() {
    const { body, errors: found } = buildAgentBody(form, create);
    setErrors(found);
    if (!body || !client) return;
    setSaving(true);
    try {
      const saved = create
        ? await createAgent(client, body)
        : await updateAgent(client, agent.id, {
            name: body.name,
            description: body.description,
            model: body.model,
            system_prompt: body.system_prompt,
            tools: body.tools,
            max_steps: body.max_steps,
            temperature: body.temperature,
          });
      onSaved(saved, create);
    } catch (e) {
      show(e);
    } finally {
      setSaving(false);
    }
  }

  const chatModels = (models.data ?? [])
    .filter((m) => m.record.spec.capabilities.includes('chat'))
    .map((m) => m.record.spec.id);
  const missingModel = form.model !== null && models.data && !chatModels.includes(form.model);

  return (
    <Modal
      onClose={onClose}
      title={create ? t('form.createTitle') : t('form.editTitle', { name: agent.name })}
      size="2xl"
    >
      <form
        className="flex flex-col gap-4"
        data-agent-form=""
        noValidate
        onSubmit={(e) => {
          e.preventDefault();
          void submit();
        }}
      >
        <Alert variant="info">
          <ShieldAlert aria-hidden />
          <AlertDescription>{t('form.adminNote')}</AlertDescription>
        </Alert>

        <div className="grid gap-4 md:grid-cols-2">
          {create ? (
            <Field id="agent-id" label={t('form.id')} error={err('id')} hint={t('form.idHint')}>
              <Input
                id="agent-id"
                value={form.id}
                aria-invalid={errors.id ? true : undefined}
                autoComplete="off"
                spellCheck={false}
                className="font-mono"
                onChange={(e) => set('id', e.target.value)}
              />
            </Field>
          ) : null}
          <Field id="agent-name" label={t('form.name')} error={err('name')}>
            <Input
              id="agent-name"
              value={form.name}
              aria-invalid={errors.name ? true : undefined}
              maxLength={200}
              onChange={(e) => set('name', e.target.value)}
            />
          </Field>
        </div>

        <Field id="agent-description" label={t('form.description')} error={err('description')}>
          <Textarea
            id="agent-description"
            value={form.description}
            rows={2}
            size="sm"
            aria-invalid={errors.description ? true : undefined}
            onChange={(e) => set('description', e.target.value)}
          />
        </Field>

        <Field id="agent-model" label={t('form.model')} hint={t('form.modelHint')}>
          {models.error && !models.data ? (
            <ErrorState error={models.error} onRetry={models.refetch} compact />
          ) : !models.data ? (
            <Skeleton className="h-10 rounded-xl" />
          ) : (
            <Select
              value={form.model ?? AUTO}
              onValueChange={(v) => set('model', v === AUTO ? null : v)}
            >
              <SelectTrigger id="agent-model" className="w-full">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value={AUTO}>{t('form.modelAuto')}</SelectItem>
                {chatModels.map((id) => (
                  <SelectItem key={id} value={id}>
                    {id}
                  </SelectItem>
                ))}
                {missingModel && form.model !== null ? (
                  <SelectItem value={form.model}>
                    {t('form.modelMissing', { id: form.model })}
                  </SelectItem>
                ) : null}
              </SelectContent>
            </Select>
          )}
        </Field>

        <Field id="agent-prompt" label={t('form.systemPrompt')} error={err('systemPrompt')}>
          <Textarea
            id="agent-prompt"
            value={form.systemPrompt}
            rows={5}
            aria-invalid={errors.systemPrompt ? true : undefined}
            className="max-h-72 font-mono text-xs"
            onChange={(e) => set('systemPrompt', e.target.value)}
          />
        </Field>

        <ToolsField tools={tools} selected={form.tools} onChange={(list) => set('tools', list)} />

        <div className="grid gap-4 md:grid-cols-2">
          <Field
            id="agent-steps"
            label={t('form.maxSteps')}
            error={err('maxSteps')}
            hint={t('form.maxStepsHint')}
          >
            <Input
              id="agent-steps"
              inputMode="numeric"
              value={form.maxSteps}
              aria-invalid={errors.maxSteps ? true : undefined}
              onChange={(e) => set('maxSteps', e.target.value)}
            />
          </Field>
          <Field
            id="agent-temperature"
            label={t('form.temperature')}
            error={err('temperature')}
            hint={t('form.temperatureHint')}
          >
            <Input
              id="agent-temperature"
              inputMode="decimal"
              value={form.temperature}
              aria-invalid={errors.temperature ? true : undefined}
              onChange={(e) => set('temperature', e.target.value)}
            />
          </Field>
        </div>

        <div className="flex items-center justify-between gap-2">
          <Button type="button" variant="outline" onClick={onClose}>
            {t('form.cancel')}
          </Button>
          <Button type="submit" loading={saving}>
            {create ? t('form.create') : t('form.save')}
          </Button>
        </div>
      </form>
    </Modal>
  );
}

function ToolsField({
  tools,
  selected,
  onChange,
}: {
  tools: { data: Tool[] | undefined; error: unknown; refetch: () => void };
  selected: string[];
  onChange: (list: string[]) => void;
}) {
  const t = useT(agentsMessages);
  const offered = (tools.data ?? []).filter((x) => !x.mcp_only);
  const known = new Set(offered.map((x) => x.name));
  const unknown = tools.data ? selected.filter((n) => !known.has(n)) : [];
  const toggle = (name: string, on: boolean) =>
    onChange(
      on ? [...selected.filter((n) => n !== name), name] : selected.filter((n) => n !== name),
    );

  return (
    <div
      role="group"
      aria-labelledby="agent-tools-label"
      className="flex flex-col gap-2"
      data-agent-tools=""
    >
      <div className="flex items-baseline justify-between gap-2">
        <p id="agent-tools-label" className="text-sm font-medium">
          {t('form.tools')}
        </p>
        <span className="text-xs text-muted-foreground tabular-nums">
          {t('form.toolsSelected', { count: selected.length })}
        </span>
      </div>
      <p className="text-xs text-muted-foreground">{t('form.toolsHint')}</p>
      {tools.error && !tools.data ? (
        <ErrorState error={tools.error} onRetry={tools.refetch} compact />
      ) : !tools.data ? (
        <div className="flex flex-col gap-2">
          {[0, 1, 2].map((i) => (
            <Skeleton key={i} className="h-14 rounded-lg" />
          ))}
        </div>
      ) : offered.length === 0 && unknown.length === 0 ? (
        <p className="text-sm text-muted-foreground">{t('form.noTools')}</p>
      ) : (
        <ul className="flex flex-col gap-2">
          {offered.map((tool) => {
            const id = `agent-tool-${tool.name}`;
            const checked = selected.includes(tool.name);
            // An unavailable tool that is already selected stays uncheckable (to remove it).
            const disabled = !tool.available && !checked;
            const text = toolText(t, tool);
            return (
              <li
                key={tool.name}
                className="flex items-start gap-3 rounded-lg border border-border p-3"
                data-tool={tool.name}
                data-available={tool.available ? 'true' : 'false'}
              >
                <Checkbox
                  id={id}
                  checked={checked}
                  disabled={disabled}
                  onCheckedChange={(v) => toggle(tool.name, v === true)}
                  className="mt-0.5"
                />
                <div className="flex min-w-0 flex-1 flex-col gap-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <Label htmlFor={id}>{text.title}</Label>
                    <code className="font-mono text-xs text-muted-foreground" data-selectable>
                      {tool.name}
                    </code>
                    {tool.admin_only && <Badge variant="warning">{t('badge.admin')}</Badge>}
                    {tool.read_only && <Badge variant="secondary">{t('badge.readOnly')}</Badge>}
                  </div>
                  {text.description && (
                    <p className="text-xs text-muted-foreground">{text.description}</p>
                  )}
                  {!tool.available && (
                    <p className="text-xs text-warning">{t('form.toolUnavailable')}</p>
                  )}
                </div>
              </li>
            );
          })}
          {unknown.map((name) => {
            const id = `agent-tool-${name}`;
            return (
              <li
                key={name}
                className="flex items-start gap-3 rounded-lg border border-dashed border-border p-3"
                data-tool={name}
                data-unknown=""
              >
                <Checkbox
                  id={id}
                  checked
                  onCheckedChange={(v) => toggle(name, v === true)}
                  className="mt-0.5"
                />
                <div className="flex min-w-0 flex-1 flex-col gap-1">
                  <Label htmlFor={id} className="font-mono text-xs">
                    {name}
                  </Label>
                  <p className="text-xs text-warning">{t('form.toolUnknown')}</p>
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
