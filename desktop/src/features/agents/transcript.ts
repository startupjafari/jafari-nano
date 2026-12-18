import type { ConversationTurn, FinishReason, RunEvent } from '../../api/agents';

/**
 * The transcript of one agent run, folded from its events (pure). The same reducer serves the
 * live SSE stream (event by event) and a saved run (`Run.events`), so both render the same.
 */
export interface ToolResult {
  ok: boolean;
  result: unknown;
  error: string | null;
  ms: number;
}

export interface ToolBlock {
  id: string;
  name: string;
  /** `undefined` when a result arrived without its call (not expected from the daemon). */
  arguments: unknown;
  result: ToolResult | null;
}

export interface StepBlock {
  step: number;
  text: string;
  tools: ToolBlock[];
}

export interface Transcript {
  runId: string | null;
  model: string | null;
  startedAt: number | null;
  steps: StepBlock[];
  final: { content: string; steps: number; finishReason: FinishReason } | null;
  error: { code: string; message: string } | null;
  cancelled: boolean;
}

export type TranscriptStatus = 'running' | 'completed' | 'failed' | 'cancelled';

export const EMPTY_TRANSCRIPT: Transcript = {
  runId: null,
  model: null,
  startedAt: null,
  steps: [],
  final: null,
  error: null,
  cancelled: false,
};

/** Replace step `n` (created at the end when missing) with `f(step)`. */
function withStep(t: Transcript, n: number, f: (s: StepBlock) => StepBlock): Transcript {
  const i = t.steps.findIndex((s) => s.step === n);
  if (i === -1) return { ...t, steps: [...t.steps, f({ step: n, text: '', tools: [] })] };
  const steps = [...t.steps];
  steps[i] = f(steps[i]!);
  return { ...t, steps };
}

export function applyEvent(t: Transcript, e: RunEvent): Transcript {
  switch (e.type) {
    case 'run':
      return { ...t, runId: e.run.id, model: e.run.model, startedAt: e.run.started_at };
    case 'step':
      return withStep(t, e.step, (s) => s);
    case 'delta':
      return withStep(t, e.step, (s) => ({ ...s, text: s.text + e.text }));
    case 'tool_call':
      return withStep(t, e.step, (s) => ({
        ...s,
        tools: [...s.tools, { id: e.id, name: e.name, arguments: e.arguments, result: null }],
      }));
    case 'tool_result': {
      const result: ToolResult = { ok: e.ok, result: e.result, error: e.error, ms: e.ms };
      // The call is normally in the same step; look everywhere before giving up.
      const owner =
        t.steps.find((s) => s.step === e.step && s.tools.some((x) => x.id === e.id)) ??
        t.steps.find((s) => s.tools.some((x) => x.id === e.id));
      if (!owner) {
        return withStep(t, e.step, (s) => ({
          ...s,
          tools: [...s.tools, { id: e.id, name: e.name, arguments: undefined, result }],
        }));
      }
      return withStep(t, owner.step, (s) => ({
        ...s,
        tools: s.tools.map((x) => (x.id === e.id ? { ...x, result } : x)),
      }));
    }
    case 'final':
      return {
        ...t,
        final: { content: e.content, steps: e.steps, finishReason: e.finish_reason },
      };
    case 'error':
      return { ...t, error: e.error };
    case 'cancelled':
      return { ...t, cancelled: true };
  }
}

export function buildTranscript(events: readonly RunEvent[]): Transcript {
  return events.reduce(applyEvent, EMPTY_TRANSCRIPT);
}

export function transcriptStatus(t: Transcript): TranscriptStatus {
  if (t.error) return 'failed';
  if (t.cancelled) return 'cancelled';
  if (t.final) return 'completed';
  return 'running';
}

/**
 * The text of a step shown above its tool calls. The last step's text is the final answer
 * itself: it is shown once, in the final block, not twice.
 */
export function stepText(t: Transcript, s: StepBlock): string {
  const last = t.steps[t.steps.length - 1];
  if (t.final && s === last && s.text.trim() === t.final.content.trim()) return '';
  return s.text;
}

/** Pretty JSON for arguments and results; strings are shown as they are. */
export function prettyJson(v: unknown): string {
  if (v === undefined) return '';
  if (typeof v === 'string') return v;
  try {
    return JSON.stringify(v, null, 2) ?? String(v);
  } catch {
    return String(v);
  }
}

/** The `conversation` of the next run: (task, final answer) pairs of the finished turns. */
export function conversationOf(
  turns: readonly { input: string; transcript: Transcript }[],
): ConversationTurn[] {
  return turns.flatMap((x) =>
    x.transcript.final
      ? [
          { role: 'user' as const, content: x.input },
          { role: 'assistant' as const, content: x.transcript.final.content },
        ]
      : [],
  );
}
