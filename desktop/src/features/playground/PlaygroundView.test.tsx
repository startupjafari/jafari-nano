import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';

import type { ChatRequest } from '../../api/types';
import { useUi } from '../../app/ui-store';
import { stopConnectionPolling, useConnection } from '../../daemon/store';
import { ConfirmProvider } from '../../shared/ui/confirm-dialog';
import { TooltipProvider } from '../../shared/ui/tooltip';
import * as fx from '../../test/fixtures';
import { connectMock, jsonResponse, wireError, type Route } from '../../test/mock-api';
import { PlaygroundView } from './PlaygroundView';
import { usePlayground, type PlayMessage } from './store';

const CONTINUE = 'Продолжи с того места, где остановился.';
const LENGTH_KEY = 'jafari-nano.desktop.playground.answer-length';

const chunk = (content: string | null, finish: string | null, extra: object = {}) =>
  `data: ${JSON.stringify({
    id: 'c',
    object: 'chat.completion.chunk',
    created: 0,
    model: 'qwen',
    choices: [{ index: 0, delta: content === null ? {} : { content }, finish_reason: finish }],
    ...extra,
  })}\n\n`;

/** A whole answer in one SSE body. */
function answer(text: string, finish: string, completionTokens = 0): Response {
  const body =
    chunk(text, null) +
    chunk(null, finish, {
      usage: { prompt_tokens: 7, completion_tokens: completionTokens, total_tokens: 7 },
    }) +
    'data: [DONE]\n\n';
  return new Response(body, { status: 200, headers: { 'content-type': 'text/event-stream' } });
}

/** An answer that streams until the test ends it. */
function openStream() {
  const enc = new TextEncoder();
  let ctl!: ReadableStreamDefaultController<Uint8Array>;
  const body = new ReadableStream<Uint8Array>({
    start(c) {
      ctl = c;
    },
  });
  return {
    response: new Response(body, {
      status: 200,
      headers: { 'content-type': 'text/event-stream' },
    }),
    push: (s: string) => ctl.enqueue(enc.encode(s)),
    end: () => {
      ctl.enqueue(enc.encode('data: [DONE]\n\n'));
      ctl.close();
    },
    /** What the daemon sends when a request is cancelled mid-stream. */
    fail: (code: string) => {
      const error = { code, message: code, retryable: false, type: 'error', request_id: 'r' };
      ctl.enqueue(enc.encode(`data: ${JSON.stringify({ error })}\n\n`));
      ctl.close();
    },
  };
}

/** Chat replies in order; every request body and `X-Request-Id` is kept. */
function chatRoute(...replies: (() => Response)[]) {
  const bodies: ChatRequest[] = [];
  const ids: string[] = [];
  const route: Route = (_url, init) => {
    bodies.push(JSON.parse(String(init.body)) as ChatRequest);
    ids.push((init.headers as Record<string, string>)['X-Request-Id'] ?? '');
    const next = replies.shift();
    if (!next) throw new Error('unexpected chat request');
    return next();
  };
  return { route, bodies, ids };
}

/** Connects a mock daemon; the returned routes can be extended by the test. */
function connect(chat: Route) {
  const routes: Record<string, unknown> = {
    '/api/v1/models': { models: fx.models },
    '/v1/chat/completions': chat,
  };
  connectMock(routes, fx.readyFull);
  return routes;
}

/** The screen with the providers `App`/`AppShell` mount around it. */
function renderView() {
  return render(
    <TooltipProvider>
      <ConfirmProvider>
        <PlaygroundView />
      </ConfirmProvider>
    </TooltipProvider>,
  );
}

async function ask(text: string) {
  fireEvent.change(screen.getByRole('textbox', { name: 'Сообщение' }), {
    target: { value: text },
  });
  fireEvent.click(screen.getByRole('button', { name: 'Отправить' }));
}

const assistants = () => document.querySelectorAll<HTMLElement>('[data-role="assistant"]');

function seed(messages: Omit<PlayMessage, 'createdAt'>[]) {
  usePlayground.setState({
    activeId: 's1',
    sessions: [
      {
        id: 's1',
        title: 't',
        createdAt: 0,
        updatedAt: 0,
        messages: messages.map((m) => ({ ...m, createdAt: 0 })),
      },
    ],
  });
}

beforeEach(() => {
  localStorage.clear();
  usePlayground.getState().clearAll();
});

afterEach(() => {
  stopConnectionPolling();
  useConnection.setState({ phase: 'init', client: null, ready: null, health: null, error: null });
});

describe('Playground: answer cut by the length limit', () => {
  it('says so under the answer and «Продолжить» continues the same session', async () => {
    let second!: ReturnType<typeof openStream>;
    const chat = chatRoute(
      () => answer('План: неделя 1 — основы, неделя 2 —', 'length', 512),
      () => (second = openStream()).response,
    );
    connect(chat.route);
    renderView();
    fireEvent.click(screen.getByRole('button', { name: 'Deep' }));
    fireEvent.click(screen.getByRole('switch', { name: 'Память сессии' }));
    await ask('Составь подробный план на месяц');

    const notice = (await screen.findByText('Ответ обрезан по лимиту длины')).closest(
      '[data-truncated]',
    ) as HTMLElement;
    expect(notice).toHaveTextContent('512 токенов');
    expect(assistants()[0]).toHaveAttribute('data-finish', 'length');
    const cont = within(notice).getByRole('button', { name: 'Продолжить' });
    expect(cont).toBeEnabled();

    fireEvent.click(cont);
    await waitFor(() => expect(chat.bodies).toHaveLength(2));
    const [first, next] = chat.bodies;
    expect(next?.messages).toEqual([
      { role: 'user', content: 'Составь подробный план на месяц' },
      { role: 'assistant', content: 'План: неделя 1 — основы, неделя 2 —' },
      { role: 'user', content: CONTINUE },
    ]);
    expect(next?.model).toBe(first?.model);
    expect(next?.nano).toEqual(first?.nano);
    expect(next?.nano).toMatchObject({ mode: 'deep', use_memory: true });
    expect(next?.nano?.session_id).toBeTruthy();
    expect(usePlayground.getState().sessions).toHaveLength(1);

    // While streaming: the notice stays on the cut answer, nothing can be continued.
    expect(screen.getByText(CONTINUE)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Стоп' })).toBeInTheDocument();
    expect(
      screen
        .queryAllByRole('button', { name: 'Продолжить' })
        .filter((b) => !b.hasAttribute('disabled')),
    ).toEqual([]);
    expect(document.querySelectorAll('[data-truncated]')).toHaveLength(1);

    await act(async () => {
      second.push(chunk('неделя 3 — практика.', null));
      second.push(chunk(null, 'stop'));
      second.end();
    });
    await waitFor(() => expect(assistants()[1]).toHaveAttribute('data-status', 'done'));
    expect(assistants()[1]).toHaveTextContent('неделя 3 — практика.');
    expect(screen.queryByRole('button', { name: 'Продолжить' })).not.toBeInTheDocument();
    expect(chat.bodies).toHaveLength(2);
  });

  it('offers «Продолжить» only under the latest answer', () => {
    connect(chatRoute().route);
    seed([
      { id: 'u1', role: 'user', content: 'q1', status: 'done' },
      {
        id: 'a1',
        role: 'assistant',
        content: 'обрезанный',
        status: 'done',
        meta: { ...meta(), finishReason: 'length' },
      },
      { id: 'u2', role: 'user', content: 'q2', status: 'done' },
      { id: 'a2', role: 'assistant', content: 'полный', status: 'done', meta: meta() },
    ]);
    renderView();
    expect(screen.getByText('Ответ обрезан по лимиту длины')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Продолжить' })).not.toBeInTheDocument();
  });

  it('does not mark a normally finished answer', async () => {
    connect(chatRoute(() => answer('Привет!', 'stop')).route);
    renderView();
    await ask('Привет');
    await waitFor(() => expect(assistants()[0]).toHaveAttribute('data-status', 'done'));
    expect(screen.queryByText('Ответ обрезан по лимиту длины')).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Продолжить' })).not.toBeInTheDocument();
  });
});

describe('Playground: stopped and failed answers', () => {
  it('marks a stopped answer as incomplete', async () => {
    let stream!: ReturnType<typeof openStream>;
    const chat = chatRoute(() => (stream = openStream()).response);
    const routes = connect(chat.route);
    renderView();
    await ask('Расскажи про TCP');
    await act(async () => stream.push(chunk('TCP — это', null)));
    // «Стоп» asks the daemon to cancel; the daemon ends the stream with a `cancelled` error.
    routes[`/api/v1/requests/${chat.ids[0]}/cancel`] = () => {
      stream.fail('cancelled');
      return jsonResponse({ id: chat.ids[0], cancelled: true });
    };
    fireEvent.click(screen.getByRole('button', { name: 'Стоп' }));
    await waitFor(() => expect(assistants()[0]).toHaveAttribute('data-status', 'cancelled'));
    expect(assistants()[0]).toHaveTextContent('TCP — это');
    expect(assistants()[0]).toHaveTextContent('Генерация остановлена, ответ неполный.');
  });

  it('marks a failed answer with the message and the stable code', async () => {
    connect(chatRoute(() => wireError('backend_error', 'llama-server died', 502)).route);
    renderView();
    await ask('Привет');
    const alert = await screen.findByRole('alert');
    expect(alert).toHaveTextContent('Ответ не получен: llama-server died');
    expect(alert).toHaveTextContent('код: backend_error');
  });

  it('offers the license terms when no model may answer until a license is accepted', async () => {
    const base = fx.models[0]!;
    const pending = {
      ...base,
      record: {
        ...base.record,
        spec: {
          ...base.record.spec,
          license: { name: 'ambiguous: Apache-2.0 | Qwen', requires_acceptance: true },
        },
        license_accepted: false,
      },
    };
    const routes = connect(
      chatRoute(() =>
        wireError(
          'permission_denied',
          'no installed model can answer until its license is accepted',
          403,
        ),
      ).route,
    );
    routes['/api/v1/models'] = { models: [pending] };
    renderView();
    await ask('Привет');
    const notice = await waitFor(() => {
      const el = document.querySelector<HTMLElement>('[data-license-required]');
      expect(el).not.toBeNull();
      return el!;
    });
    expect(notice).toHaveTextContent('Нужно принять лицензию модели');
    expect(notice).not.toHaveTextContent('no installed model');
    fireEvent.click(
      screen.getByRole('button', { name: `Условия: ${base.record.spec.display_name}` }),
    );
    // The Models section opens this model's card on its License tab.
    expect(useUi.getState().section).toBe('models');
    expect(useUi.getState().modelRequest).toEqual({ id: base.record.spec.id, tab: 'license' });
  });

  it('marks an answer stopped before its first token', () => {
    connect(chatRoute().route);
    seed([
      { id: 'u1', role: 'user', content: 'q', status: 'done' },
      { id: 'a1', role: 'assistant', content: '', status: 'cancelled' },
    ]);
    renderView();
    expect(screen.getByText('Генерация остановлена до начала ответа.')).toBeInTheDocument();
  });
});

describe('Playground: answer length', () => {
  it('sends no max_tokens on «Авто»', async () => {
    const chat = chatRoute(() => answer('ok', 'stop'));
    connect(chat.route);
    renderView();
    expect(screen.getByRole('combobox', { name: 'Длина ответа' })).toHaveTextContent('Авто');
    await ask('q');
    await waitFor(() => expect(chat.bodies).toHaveLength(1));
    expect(chat.bodies[0]).not.toHaveProperty('max_tokens');
  });

  it('sends the length saved on this device and records it on the answer', async () => {
    localStorage.setItem(LENGTH_KEY, JSON.stringify('2048'));
    const chat = chatRoute(() => answer('ok', 'stop'));
    connect(chat.route);
    renderView();
    expect(screen.getByRole('combobox', { name: 'Длина ответа' })).toHaveTextContent('2048');
    await ask('q');
    await waitFor(() => expect(assistants()[0]).toHaveAttribute('data-status', 'done'));
    expect(chat.bodies[0]?.max_tokens).toBe(2048);
    expect(usePlayground.getState().sessions[0]?.messages[1]?.meta?.maxTokens).toBe(2048);
  });
});

describe('Playground: history', () => {
  it('deletes a dialog only after confirmation', async () => {
    connect(chatRoute().route);
    seed([{ id: 'u1', role: 'user', content: 'q', status: 'done' }]);
    renderView();
    const del = screen.getByRole('button', { name: 'Удалить «t»' });

    fireEvent.click(del);
    let dialog = await screen.findByRole('alertdialog');
    expect(dialog).toHaveTextContent('Удалить диалог?');
    fireEvent.click(within(dialog).getByRole('button', { name: 'Отмена' }));
    await waitFor(() => expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument());
    expect(usePlayground.getState().sessions).toHaveLength(1);

    fireEvent.click(del);
    dialog = await screen.findByRole('alertdialog');
    fireEvent.click(within(dialog).getByRole('button', { name: 'Удалить' }));
    await waitFor(() => expect(usePlayground.getState().sessions).toHaveLength(0));
  });
});

function meta() {
  return {
    requestId: 'r',
    model: 'qwen',
    finishReason: 'stop',
    nano: null,
    usage: null,
    clientMs: 10,
    clientTtftMs: null,
    mode: 'standard' as const,
    pinnedModel: 'auto',
  };
}
