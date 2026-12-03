import { beforeEach, describe, expect, it, vi } from 'vitest';

const KEY = 'jafari-nano.desktop.playground';

async function freshStore() {
  vi.resetModules();
  return (await import('./store')).usePlayground;
}

describe('usePlayground', () => {
  beforeEach(() => localStorage.clear());

  it('creates sessions, titles them by the first user message and persists the history', async () => {
    const store = await freshStore();
    const sid = store.getState().newSession();
    const mid = store
      .getState()
      .addMessage(sid, { role: 'user', content: '  Сколько   будет 2+2?  ', status: 'done' });
    const s = store.getState().sessions[0];
    expect(store.getState().activeId).toBe(sid);
    expect(s?.title).toBe('Сколько будет 2+2?');
    expect(s?.messages[0]?.id).toBe(mid);
    const saved = JSON.parse(localStorage.getItem(KEY)!) as { sessions: { messages: unknown[] }[] };
    expect(saved.sessions[0]?.messages).toHaveLength(1);
  });

  it('streams deltas in memory and saves on the final patch', async () => {
    const store = await freshStore();
    const sid = store.getState().newSession();
    const aid = store
      .getState()
      .addMessage(sid, { role: 'assistant', content: '', status: 'streaming' });
    store.getState().appendDelta(sid, aid, 'Че');
    store.getState().appendDelta(sid, aid, 'тыре');
    const persisted = () =>
      (
        JSON.parse(localStorage.getItem(KEY)!) as {
          sessions: { messages: { content: string }[] }[];
        }
      ).sessions[0]?.messages[0]?.content;
    expect(store.getState().sessions[0]?.messages[0]?.content).toBe('Четыре');
    expect(persisted()).toBe('');
    store.getState().patchMessage(sid, aid, { status: 'done' });
    expect(persisted()).toBe('Четыре');
  });

  it('marks a stream interrupted by a restart as cancelled', async () => {
    localStorage.setItem(
      KEY,
      JSON.stringify({
        activeId: 's1',
        sessions: [
          {
            id: 's1',
            title: 't',
            createdAt: 0,
            updatedAt: 0,
            messages: [
              { id: 'm1', role: 'assistant', content: 'нач', status: 'streaming', createdAt: 0 },
            ],
          },
        ],
      }),
    );
    const store = await freshStore();
    expect(store.getState().sessions[0]?.messages[0]?.status).toBe('cancelled');
  });

  it('survives corrupt storage and removes sessions', async () => {
    localStorage.setItem(KEY, '{not json');
    const store = await freshStore();
    expect(store.getState().sessions).toEqual([]);
    const a = store.getState().newSession();
    const b = store.getState().newSession();
    store.getState().remove(b);
    expect(store.getState().activeId).toBe(a);
    store.getState().clearAll();
    expect(store.getState().sessions).toEqual([]);
  });
});

describe('answer length', () => {
  beforeEach(() => localStorage.clear());

  it('is «Авто» by default and for an unknown stored value, and persists per device', async () => {
    const { readAnswerLength, writeAnswerLength, maxTokensOf } = await import('./store');
    expect(readAnswerLength()).toBe('auto');
    localStorage.setItem('jafari-nano.desktop.playground.answer-length', JSON.stringify(99999));
    expect(readAnswerLength()).toBe('auto');
    writeAnswerLength('1024');
    expect(readAnswerLength()).toBe('1024');
    expect(maxTokensOf('auto')).toBeUndefined();
    expect(maxTokensOf('1024')).toBe(1024);
    expect(maxTokensOf('2048')).toBe(2048);
  });
});
