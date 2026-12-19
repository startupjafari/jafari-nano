import { create } from 'zustand';

import type { Mode, NanoExtension, Usage } from '../../api/types';
import { readJson, writeJson } from '../../lib/storage';
import type { MessageAttachment } from './attachments';

/**
 * Playground sessions: the user's own conversations, kept on this device (localStorage)
 * so the history survives a restart. Each session also has a `nano.session_id`, so the
 * engine's memory (when enabled) follows the same conversation.
 */
export interface PlayMeta {
  requestId: string;
  model: string | null;
  finishReason: string | null;
  nano: NanoExtension | null;
  usage: Usage | null;
  clientMs: number;
  clientTtftMs: number | null;
  mode: Mode;
  pinnedModel: string;
  /** `max_tokens` the Desktop asked for; absent when the engine chose the length («Авто»). */
  maxTokens?: number;
}

export interface PlayMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  status: 'done' | 'streaming' | 'error' | 'cancelled';
  error?: { code: string; message: string };
  meta?: PlayMeta;
  /** Files and images attached to a user message (names, sizes, server ids; no image data). */
  attachments?: MessageAttachment[];
  /** An assistant message that is a «read the whole file» job (`…/digest`). */
  digest?: PlayDigest;
  createdAt: number;
}

/** Progress of a «read the whole file» job shown as an assistant message. */
export interface PlayDigest {
  jobId: string;
  documentId: string;
  name: string;
  /** 0..1, `null` = unknown. */
  progress: number | null;
  note: string | null;
}

export interface PlaySession {
  id: string;
  title: string;
  createdAt: number;
  updatedAt: number;
  messages: PlayMessage[];
}

const KEY = 'jafari-nano.desktop.playground';
const LENGTH_KEY = 'jafari-nano.desktop.playground.answer-length';
const MAX_SESSIONS = 50;
const MAX_MESSAGES = 200;

/**
 * «Длина ответа»: `auto` sends no `max_tokens` (the engine picks the length for the task
 * class); a number asks for up to that many tokens, and the engine clamps it to the
 * mode's ceiling. A per-device setting, like the history.
 */
export type AnswerLength = 'auto' | '1024' | '2048';

export const ANSWER_LENGTHS: readonly AnswerLength[] = ['auto', '1024', '2048'];

export function readAnswerLength(): AnswerLength {
  const v = readJson<unknown>(LENGTH_KEY, 'auto');
  return ANSWER_LENGTHS.includes(v as AnswerLength) ? (v as AnswerLength) : 'auto';
}

export function writeAnswerLength(v: AnswerLength): void {
  writeJson(LENGTH_KEY, v);
}

/** `max_tokens` for the chat request; `undefined` leaves the choice to the engine. */
export function maxTokensOf(v: AnswerLength): number | undefined {
  return v === 'auto' ? undefined : Number(v);
}

function uid(prefix: string): string {
  const c = globalThis.crypto;
  const r = c && 'randomUUID' in c ? c.randomUUID() : `${Date.now()}-${Math.random()}`;
  return `${prefix}-${r}`;
}

interface Persisted {
  sessions: PlaySession[];
  activeId: string | null;
}

interface PlaygroundState extends Persisted {
  newSession: () => string;
  select: (id: string) => void;
  remove: (id: string) => void;
  clearAll: () => void;
  addMessage: (sessionId: string, m: Omit<PlayMessage, 'id' | 'createdAt'>) => string;
  patchMessage: (sessionId: string, messageId: string, patch: Partial<PlayMessage>) => void;
  appendDelta: (sessionId: string, messageId: string, delta: string) => void;
}

function load(): Persisted {
  const p = readJson<Persisted>(KEY, { sessions: [], activeId: null });
  if (!Array.isArray(p.sessions)) return { sessions: [], activeId: null };
  // A stream cannot survive a restart: mark leftovers as interrupted.
  const sessions = p.sessions.map((s) => ({
    ...s,
    messages: s.messages.map((m) =>
      m.status === 'streaming' ? { ...m, status: 'cancelled' as const } : m,
    ),
  }));
  return { sessions, activeId: p.activeId };
}

function save(s: Persisted) {
  writeJson(KEY, {
    activeId: s.activeId,
    sessions: s.sessions.slice(0, MAX_SESSIONS).map((x) => ({
      ...x,
      messages: x.messages.slice(-MAX_MESSAGES),
    })),
  });
}

/** Title from the first message; empty = untitled (the screen shows «Новый диалог» in its language). */
function titleOf(text: string): string {
  const t = text.replace(/\s+/g, ' ').trim();
  return t.length > 48 ? `${t.slice(0, 47)}…` : t;
}

export const usePlayground = create<PlaygroundState>((set, get) => {
  const update = (fn: (s: Persisted) => Persisted, persist = true) => {
    const next = fn({ sessions: get().sessions, activeId: get().activeId });
    set(next);
    if (persist) save(next);
  };
  const mapSession = (id: string, f: (s: PlaySession) => PlaySession) => (st: Persisted) => ({
    ...st,
    sessions: st.sessions.map((s) => (s.id === id ? f(s) : s)),
  });

  return {
    ...load(),
    newSession() {
      const now = Date.now();
      const s: PlaySession = {
        id: uid('play'),
        title: '',
        createdAt: now,
        updatedAt: now,
        messages: [],
      };
      update((st) => ({ sessions: [s, ...st.sessions], activeId: s.id }));
      return s.id;
    },
    select(id) {
      update((st) => ({ ...st, activeId: id }));
    },
    remove(id) {
      update((st) => {
        const sessions = st.sessions.filter((s) => s.id !== id);
        return { sessions, activeId: st.activeId === id ? (sessions[0]?.id ?? null) : st.activeId };
      });
    },
    clearAll() {
      update(() => ({ sessions: [], activeId: null }));
    },
    addMessage(sessionId, m) {
      const id = uid('msg');
      update(
        mapSession(sessionId, (s) => ({
          ...s,
          title: s.messages.length === 0 && m.role === 'user' ? titleOf(m.content) : s.title,
          updatedAt: Date.now(),
          messages: [...s.messages, { ...m, id, createdAt: Date.now() }],
        })),
      );
      return id;
    },
    patchMessage(sessionId, messageId, patch) {
      update(
        mapSession(sessionId, (s) => ({
          ...s,
          updatedAt: Date.now(),
          messages: s.messages.map((m) => (m.id === messageId ? { ...m, ...patch } : m)),
        })),
        patch.status !== 'streaming',
      );
    },
    appendDelta(sessionId, messageId, delta) {
      // Deltas are not persisted one by one; the final patch saves the message.
      update(
        mapSession(sessionId, (s) => ({
          ...s,
          messages: s.messages.map((m) =>
            m.id === messageId ? { ...m, content: m.content + delta } : m,
          ),
        })),
        false,
      );
    },
  };
});
