import type { NanoClient, RequestOptions } from './client';
import { NanoApiError, isWireErrorEnvelope } from './errors';
import { SseParser } from './sse';

/**
 * Agents and MCP of the daemon (ТЗ-3 «Агенты»): the tool registry, agent CRUD, agent runs
 * (SSE stream, history, cancel) and the MCP server description. Wire types mirror the JSON of
 * `/api/v1/tools`, `/api/v1/agents*` and `/api/v1/mcp`.
 *
 * Every call goes through `NanoClient` (the only module that does network I/O). Create,
 * update and delete are admin-only: other keys get `403 permission_denied`.
 */

// ---------------------------------------------------------------- wire types

/** `GET /api/v1/tools` → `{ tools }`. `input_schema` is a JSON Schema object. */
export interface Tool {
  name: string;
  title: string;
  description: string;
  input_schema: Record<string, unknown>;
  admin_only: boolean;
  read_only: boolean;
  /** Exposed over MCP only: not offered to agents. */
  mcp_only: boolean;
  /** `false`: the tool exists but cannot run on this daemon (e.g. no engine). */
  available: boolean;
}

export interface Agent {
  id: string;
  name: string;
  description: string;
  /** `null`: the daemon picks a chat model at run time. */
  model: string | null;
  system_prompt: string;
  tools: string[];
  /** 1..16 */
  max_steps: number;
  /** 0..2 */
  temperature: number;
  preset: boolean;
  /** Unix seconds. */
  created_at: number;
  updated_at: number;
}

/** `PUT /api/v1/agents/{id}`: present fields replace the stored ones. */
export interface AgentUpdateBody {
  name?: string;
  description?: string;
  model?: string | null;
  system_prompt?: string;
  tools?: string[];
  max_steps?: number;
  temperature?: number;
}

/** `POST /api/v1/agents`: `id` matches `[a-z0-9][a-z0-9_-]{0,63}`, generated when absent. */
export interface AgentCreateBody extends AgentUpdateBody {
  id?: string;
  name: string;
}

export interface ConversationTurn {
  role: 'user' | 'assistant';
  content: string;
}

export interface RunBody {
  /** 1..16000 characters. */
  input: string;
  conversation?: ConversationTurn[];
}

export type FinishReason = 'stop' | 'max_steps' | 'length';

/** One object of the run stream (`data: <json>`), also stored in `Run.events`. */
export type RunEvent =
  | {
      type: 'run';
      run: { id: string; agent_id: string; model: string; started_at: number };
    }
  | { type: 'step'; step: number }
  | { type: 'delta'; step: number; text: string }
  | {
      type: 'tool_call';
      step: number;
      id: string;
      name: string;
      arguments: unknown;
    }
  | {
      type: 'tool_result';
      step: number;
      id: string;
      name: string;
      ok: boolean;
      result: unknown;
      error: string | null;
      ms: number;
    }
  | { type: 'final'; content: string; steps: number; finish_reason: FinishReason }
  | { type: 'error'; error: { code: string; message: string } }
  | { type: 'cancelled' };

export type RunStatus = 'running' | 'completed' | 'failed' | 'cancelled';

/** `GET /api/v1/agents/{id}/runs` → `{ runs }`, newest first; `input` is a ≤200-char preview. */
export interface RunSummary {
  id: string;
  agent_id: string;
  model: string | null;
  status: RunStatus;
  input: string;
  started_at: number;
  finished_at: number | null;
  steps: number;
}

/** `GET /api/v1/agents/{id}/runs/{run}`: the full input, the outcome and every event. */
export interface Run extends RunSummary {
  output: string | null;
  error: { code: string; message: string } | null;
  events: RunEvent[];
}

export interface McpTool {
  name: string;
  title: string;
  description: string;
  admin_only: boolean;
}

/** `GET /api/v1/mcp`. */
export interface McpInfo {
  enabled: boolean;
  protocol_version: string;
  server_name: string;
  server_version: string;
  http_url: string;
  stdio: { command: string; args: string[] };
  auth_required: boolean;
  tools: McpTool[];
  /** URI templates, e.g. `nano://models/{id}`. */
  resources: string[];
}

// ---------------------------------------------------------------- calls

const enc = encodeURIComponent;
const agentPath = (id: string) => `/api/v1/agents/${enc(id)}`;

export async function listTools(c: NanoClient, opts?: RequestOptions): Promise<Tool[]> {
  return (await c.json<{ tools: Tool[] }>('GET', '/api/v1/tools', undefined, opts)).tools;
}

export async function listAgents(c: NanoClient, opts?: RequestOptions): Promise<Agent[]> {
  return (await c.json<{ agents: Agent[] }>('GET', '/api/v1/agents', undefined, opts)).agents;
}

export function getAgent(c: NanoClient, id: string, opts?: RequestOptions): Promise<Agent> {
  return c.json<Agent>('GET', agentPath(id), undefined, opts);
}

export function createAgent(c: NanoClient, body: AgentCreateBody): Promise<Agent> {
  return c.json<Agent>('POST', '/api/v1/agents', body);
}

export function updateAgent(c: NanoClient, id: string, body: AgentUpdateBody): Promise<Agent> {
  return c.json<Agent>('PUT', agentPath(id), body);
}

export function deleteAgent(c: NanoClient, id: string): Promise<{ deleted: string }> {
  return c.json<{ deleted: string }>('DELETE', agentPath(id));
}

export async function listRuns(
  c: NanoClient,
  agentId: string,
  opts?: RequestOptions,
): Promise<RunSummary[]> {
  return (
    await c.json<{ runs: RunSummary[] }>('GET', `${agentPath(agentId)}/runs`, undefined, opts)
  ).runs;
}

export function getRun(
  c: NanoClient,
  agentId: string,
  runId: string,
  opts?: RequestOptions,
): Promise<Run> {
  return c.json<Run>('GET', `${agentPath(agentId)}/runs/${enc(runId)}`, undefined, opts);
}

export function cancelRun(
  c: NanoClient,
  agentId: string,
  runId: string,
): Promise<{ cancelled: boolean }> {
  return c.json<{ cancelled: boolean }>('POST', `${agentPath(agentId)}/runs/${enc(runId)}/cancel`);
}

/** `stream: false`: waits for the whole run (no client timeout — a run may take minutes). */
export function runAgentSync(c: NanoClient, agentId: string, body: RunBody): Promise<Run> {
  return c.json<Run>(
    'POST',
    `${agentPath(agentId)}/runs`,
    { ...body, stream: false },
    { timeoutMs: 0 },
  );
}

export function getMcp(c: NanoClient, opts?: RequestOptions): Promise<McpInfo> {
  return c.json<McpInfo>('GET', '/api/v1/mcp', undefined, opts);
}

// ---------------------------------------------------------------- run stream

const EVENT_TYPES = new Set<RunEvent['type']>([
  'run',
  'step',
  'delta',
  'tool_call',
  'tool_result',
  'final',
  'error',
  'cancelled',
]);

/**
 * One `data:` payload of the run stream: `'done'` for `[DONE]`, the event, or `null` for an
 * object of an unknown type (a newer daemon: skipped rather than breaking the stream). Not
 * JSON → `bad_response`; an error envelope (`{"error":{code,message,…}}` without `type`) →
 * that error as an `error` event.
 */
export function parseRunEvent(data: string): RunEvent | 'done' | null {
  if (data.trim() === '[DONE]') return 'done';
  let v: unknown;
  try {
    v = JSON.parse(data);
  } catch {
    throw new NanoApiError('bad_response', 'a run stream event is not JSON');
  }
  if (typeof v !== 'object' || v === null) return null;
  const type = (v as { type?: unknown }).type;
  if (typeof type === 'string' && EVENT_TYPES.has(type as RunEvent['type'])) return v as RunEvent;
  if (type === undefined && isWireErrorEnvelope(v)) {
    return { type: 'error', error: { code: v.error.code, message: v.error.message } };
  }
  return null;
}

function alreadyReported(): void {}

export interface RunStreamHandlers {
  onEvent: (e: RunEvent) => void;
  /** The run id, as soon as it is known (`X-Nano-Run-Id` header, else the `run` event). */
  onRunId?: (id: string) => void;
  /** Aborting stops reading; the run on the daemon is stopped by `cancelRun`. */
  signal?: AbortSignal;
}

export interface RunStreamResult {
  runId: string | null;
  /** `[DONE]` arrived (the stream was not cut). */
  done: boolean;
}

/**
 * `POST /api/v1/agents/{id}/runs` streaming (default): every event goes to `onEvent` in
 * order. An HTTP error before the stream is thrown as `NanoApiError`; an `error` event after
 * it is delivered as an event (the run has its own outcome). Aborting `signal` throws
 * `NanoApiError('aborted')`.
 */
export async function streamRun(
  c: NanoClient,
  agentId: string,
  body: RunBody,
  h: RunStreamHandlers,
): Promise<RunStreamResult> {
  const res = await c.raw('POST', `${agentPath(agentId)}/runs`, {
    body: JSON.stringify({ ...body, stream: true }),
    headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
    signal: h.signal,
    timeoutMs: 0,
  });
  if (!res.ok) throw await c.errorFrom(res);
  if (!res.body) throw new NanoApiError('bad_response', 'the stream has no body');
  let runId = res.headers.get('x-nano-run-id');
  if (runId) h.onRunId?.(runId);
  // `NanoClient.raw` ties the signal to the request only until the headers arrive: reading
  // the body is stopped here, by cancelling the reader (a pending read then ends).
  const reader = res.body.getReader();
  // Cancelling a stream that already failed rejects with that failure, reported by `read`.
  const stop = () => void reader.cancel().catch(alreadyReported);
  if (h.signal?.aborted) stop();
  h.signal?.addEventListener('abort', stop, { once: true });
  const decoder = new TextDecoder();
  const parser = new SseParser();
  let done = false;
  try {
    for (;;) {
      const chunk = await reader.read();
      const text = chunk.done ? decoder.decode() : decoder.decode(chunk.value, { stream: true });
      for (const ev of parser.push(text)) {
        const parsed = parseRunEvent(ev.data);
        if (parsed === 'done') {
          done = true;
          break;
        }
        if (!parsed) continue;
        if (parsed.type === 'run' && !runId) {
          runId = parsed.run.id;
          h.onRunId?.(runId);
        }
        h.onEvent(parsed);
        if (h.signal?.aborted) break;
      }
      if (done || chunk.done || h.signal?.aborted) break;
    }
  } catch (e) {
    if (h.signal?.aborted) throw new NanoApiError('aborted', 'cancelled');
    if (e instanceof NanoApiError) throw e;
    throw new NanoApiError('network', e instanceof Error ? e.message : String(e));
  } finally {
    h.signal?.removeEventListener('abort', stop);
    stop();
  }
  if (h.signal?.aborted) throw new NanoApiError('aborted', 'cancelled');
  return { runId, done };
}
