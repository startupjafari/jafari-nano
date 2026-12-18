import type { Agent, AgentCreateBody } from '../../api/agents';
import type { agentsMessages } from './messages';

/** The create/edit form of an agent: string fields as typed, validated into an API body. */
export interface AgentForm {
  id: string;
  name: string;
  description: string;
  /** `null` — the daemon picks a chat model at run time. */
  model: string | null;
  systemPrompt: string;
  tools: string[];
  maxSteps: string;
  temperature: string;
}

export const LIMITS = {
  name: 80,
  description: 500,
  systemPrompt: 8000,
  minSteps: 1,
  maxSteps: 16,
  minTemperature: 0,
  maxTemperature: 2,
} as const;

export const ID_RE = /^[a-z0-9][a-z0-9_-]{0,63}$/;

type Key = keyof typeof agentsMessages.ru;
export interface FieldIssue {
  key: Key;
  vars?: Record<string, number>;
}
export type FormErrors = Partial<
  Record<'id' | 'name' | 'description' | 'systemPrompt' | 'maxSteps' | 'temperature', FieldIssue>
>;

export function emptyForm(): AgentForm {
  return {
    id: '',
    name: '',
    description: '',
    model: null,
    systemPrompt: '',
    tools: [],
    maxSteps: '6',
    temperature: '0.2',
  };
}

export function formOf(a: Agent): AgentForm {
  return {
    id: a.id,
    name: a.name,
    description: a.description,
    model: a.model,
    systemPrompt: a.system_prompt,
    tools: [...a.tools],
    maxSteps: String(a.max_steps),
    temperature: String(a.temperature),
  };
}

/** A decimal typed with a comma is accepted (the kk/ru keyboard habit). */
function parseNumber(s: string): number | null {
  const t = s.trim().replace(',', '.');
  if (t === '' || !/^-?\d+(\.\d+)?$/.test(t)) return null;
  return Number(t);
}

/**
 * Validate against the API limits. `create`: the body for `POST` (with `id` when given);
 * otherwise the body for `PUT` (every field, so the stored agent becomes exactly the form).
 */
export function buildAgentBody(
  form: AgentForm,
  create: boolean,
): { body: AgentCreateBody | null; errors: FormErrors } {
  const errors: FormErrors = {};
  const name = form.name.trim();
  const id = form.id.trim();
  if (create && id && !ID_RE.test(id)) errors.id = { key: 'err.id' };
  if (!name) errors.name = { key: 'err.name' };
  else if (name.length > LIMITS.name)
    errors.name = { key: 'err.tooLong', vars: { max: LIMITS.name } };
  if (form.description.length > LIMITS.description)
    errors.description = { key: 'err.tooLong', vars: { max: LIMITS.description } };
  if (form.systemPrompt.length > LIMITS.systemPrompt)
    errors.systemPrompt = { key: 'err.tooLong', vars: { max: LIMITS.systemPrompt } };
  const steps = parseNumber(form.maxSteps);
  if (
    steps === null ||
    !Number.isInteger(steps) ||
    steps < LIMITS.minSteps ||
    steps > LIMITS.maxSteps
  )
    errors.maxSteps = { key: 'err.int', vars: { min: LIMITS.minSteps, max: LIMITS.maxSteps } };
  const temperature = parseNumber(form.temperature);
  if (
    temperature === null ||
    temperature < LIMITS.minTemperature ||
    temperature > LIMITS.maxTemperature
  )
    errors.temperature = {
      key: 'err.range',
      vars: { min: LIMITS.minTemperature, max: LIMITS.maxTemperature },
    };
  if (Object.keys(errors).length > 0) return { body: null, errors };
  return {
    body: {
      ...(create && id ? { id } : {}),
      name,
      description: form.description.trim(),
      model: form.model,
      system_prompt: form.systemPrompt,
      tools: [...form.tools],
      max_steps: steps!,
      temperature: temperature!,
    },
    errors,
  };
}
